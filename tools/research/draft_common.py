"""Shared parts of the drafting study: prompts, shared noise, both drafters, speculative generation.

The target is the original checkpoint in oMLX's MLX model code, as loaded by probe.py.
"""

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.cache import make_prompt_cache
from omlx.patches.inkling2.dspark import load_inkling2_dspark_model
from probe import EOS, TARGET

DRAFT = Path.home() / ".cache/ink-metal/draft-stock"
OUT = Path.home() / ".cache/ink-metal/research/draft"
TAPS, BLOCK, TOPK, MASK, CAP, VOCAB = [5, 23, 41, 48], 8, 16, 200056, 30.0, 200058
SEED = 1234
mx.set_cache_limit(2 << 30)

# Never used to fit anything.
HELD_OUT = {
    "h-go": "Write a Go function that merges two sorted channels of ints into one sorted channel. Explain edge cases.",
    "h-bug": "This Python code sometimes prints the wrong total, why?\n\ntotal = 0\ndef add(xs=[]):\n    global total\n"
    "    xs.append(1)\n    total += len(xs)\nfor _ in range(3): add()\nprint(total)",
    "h-regex": "Give me a regular expression for IPv4 addresses that rejects octets above 255, with a breakdown.",
    "h-geom": "A circle is inscribed in a right triangle with legs 9 and 12. Find its radius and the area outside it.",
    "h-logic": "Three boxes are labelled apples, oranges and mixed, and every label is wrong. You may draw one fruit "
    "from one box. How do you label them all correctly?",
    "h-letter": "Write a polite but firm letter to a landlord about heating that has been broken for two weeks.",
    "h-bio": "How does a vaccine train the immune system? Answer for someone who studied biology years ago.",
    "h-poem": "Write a poem of four stanzas about the first snow in a harbour town.",
    "h-json": "Turn this into JSON with sensible keys: Maria Lopez, 34, lives in Porto, two cats (Nico, Lua), works as "
    "a marine engineer since 2015.",
    "h-spanish": "Explica en español las diferencias entre el pretérito perfecto y el indefinido, con ejemplos.",
}

# Used only to fit the exit probes.
FIT = {
    "f-heap": "Implement a binary heap in C with push and pop, and show how to test it.",
    "f-react": "Write a React hook that debounces a value, and explain when not to use it.",
    "f-bash": "Write a bash script that finds the ten largest files under a folder and prints them in human units.",
    "f-async": "Explain Python's asyncio event loop with a small example that downloads several pages.",
    "f-git": "What is the difference between git merge and git rebase? When should a team prefer each?",
    "f-calc": "Differentiate f(x) = x^2 * sin(3x) and find the slope at x = 0 and x = pi.",
    "f-comb": "In how many ways can 8 people sit around a round table if two of them refuse to sit together?",
    "f-inv": "I invest 5000 at 4 percent compounded monthly. How much do I have after 7 years? Show each step.",
    "f-phys": "A ball is thrown upward at 20 m/s from a 15 m roof. When does it hit the ground?",
    "f-hist": "Why did the Roman Republic fall? Give the main arguments historians make.",
    "f-cook": "I have eggs, spinach, feta and stale bread. Suggest two dinners with instructions.",
    "f-mail": "Draft an email asking a colleague to review a design document by Friday, friendly tone.",
    "f-story": "Write the opening scene of a mystery set on a night train through the Alps.",
    "f-econ": "Explain inflation and interest rates to a teenager, with one everyday example.",
    "f-dog": "My dog barks at the doorbell. Give me a two week training plan.",
    "f-french": "Traduis en français et explique les choix difficiles: 'It was raining cats and dogs, so we left.'",
    "f-table": "Compare electric, hybrid and petrol cars in a table: cost, range, maintenance, emissions.",
    "f-kernel": "What happens between pressing a key and a letter appearing in a terminal? Go through the layers.",
    "f-sql": "Design a database schema for a small library with loans and reservations, as CREATE TABLE statements.",
    "f-philo": "Summarise the trolley problem and two serious objections to utilitarian answers.",
}


def bench_prompts() -> dict[str, str]:
    return json.loads(Path("bench/prompts.json").read_text())


def gumbel(position, tokens, xp=np, seed=SEED):
    """Gumbel noise from a counter-based hash of (seed, position, token); the same for drafter and target."""

    def u32(value):
        return xp.array(value, dtype=xp.uint32)

    x = (xp.array(position).astype(xp.uint32) * u32(0x9E3779B1)) ^ (
        tokens.astype(xp.uint32) * u32(0x85EBCA77) + u32(seed)
    )
    for shift, factor in ((16, 0x85EBCA6B), (13, 0xC2B2AE35)):
        x = (x ^ (x >> u32(shift))) * u32(factor)
    x = x ^ (x >> u32(16))
    v = (x.astype(xp.float32) + 0.5) * 2.0**-32
    return -xp.log(-xp.log1p(-v * (1 - 2.0**-24)))


def rms(x: mx.array, w: mx.array, eps: float = 1e-6) -> mx.array:
    return mx.fast.rms_norm(x, w, eps)


class DFlash2:
    """The DFlash2 drafter over all requested anchor positions at once, FP32 unless `quant` is given."""

    layers = 5

    def __init__(self, model, quant: tuple[int, int] | None = None, embed_norm: bool = True):
        raw = mx.load(str(DRAFT / "model.safetensors"))
        self.w = {k: v if "codebook" in k else v.astype(mx.float32) for k, v in raw.items()}
        if quant:
            bits, group = quant
            for k, v in self.w.items():
                if "_proj.weight" in k or k == "fc.weight":
                    packed = mx.quantize(v.astype(mx.bfloat16), group_size=group, bits=bits)
                    self.w[k] = mx.dequantize(*packed, group_size=group, bits=bits).astype(mx.float32)
        mx.eval(self.w)
        text = model.model
        self.embed = (lambda t: text.embed_norm(text.embed(t))) if embed_norm else text.embed
        self.head = model.lm_head

    def context(self, taps: mx.array, start: int) -> list[tuple[mx.array, mx.array]]:
        """Keys and values of context rows; taps is [T, 4 * 2304], concatenated in tap order."""
        ctx = rms(taps.astype(mx.float32) @ self.w["fc.weight"].T, self.w["hidden_norm.weight"])
        return [self.kv(i, ctx[None], start) for i in range(self.layers)]

    def kv(self, layer: int, x: mx.array, offset) -> tuple[mx.array, mx.array]:
        p, (b, n, _) = f"layers.{layer}.self_attn.", x.shape
        k = rms((x @ self.w[p + "k_proj.weight"].T).reshape(b, n, 8, 128), self.w[p + "k_norm.weight"])
        v = (x @ self.w[p + "v_proj.weight"].T).reshape(b, n, 8, 128)
        return self.rope(k.transpose(0, 2, 1, 3), offset), v.transpose(0, 2, 1, 3)

    @staticmethod
    def rope(x: mx.array, offset) -> mx.array:
        return mx.fast.rope(x, 128, traditional=False, base=10000.0, scale=1.0, offset=offset)

    def conv(self, x: mx.array, dyn: mx.array, base: mx.array) -> mx.array:
        """Two-tap causal conv inside the block; the first row has no predecessor."""
        previous = mx.concatenate([mx.zeros_like(x[:, :1]), x[:, :-1]], axis=1)
        taps = base + mx.repeat(dyn, 16, axis=-1)
        return taps[:, :, 0] * x + taps[:, :, 1] * previous

    def block(self, anchors, positions, kv, window: int = 2048, size: int = BLOCK, known=None, gap: int = 0):
        """Draft blocks for anchors at `positions`: hidden rows 1.. [B, size - 1, H] and head logits.

        `known` [B, n] are tokens after the anchor to take as given instead of masks. The last `gap` positions
        before the anchor are missing from the context.
        """
        b, given = anchors.shape[0], 0 if known is None else known.shape[1]
        tokens = [anchors[:, None], mx.full((b, size - 1 - given), MASK, anchors.dtype)]
        tokens = mx.concatenate(tokens if known is None else [tokens[0], known, tokens[1]], axis=1)
        h = self.embed(tokens).astype(mx.float32)
        t = kv[0][0].shape[2]
        at = mx.arange(t)[None]
        seen = (at < positions[:, None] - gap) & (at > positions[:, None] - window)
        mask = mx.concatenate([seen, mx.ones((b, size), mx.bool_)], axis=1)[:, None, None]
        for i in range(self.layers):
            p, w = f"layers.{i}.", self.w
            x = rms(h, w[p + "input_layernorm.weight"])
            d = (x @ w[p + "attention_conv.kernel_projection.weight"].T).reshape(b, size, 2, 2, 144)
            x = self.conv(x, d[:, :, 0], w[p + "attention_conv.base_kernel"][0])
            q = rms(
                (x @ w[p + "self_attn.q_proj.weight"].T).reshape(b, size, 32, 128), w[p + "self_attn.q_norm.weight"]
            )
            q = self.rope(q.transpose(0, 2, 1, 3), positions)
            k, v = self.kv(i, x, positions)
            k = mx.concatenate([mx.broadcast_to(kv[i][0], (b, *kv[i][0].shape[1:])), k], axis=2)
            v = mx.concatenate([mx.broadcast_to(kv[i][1], (b, *kv[i][1].shape[1:])), v], axis=2)
            o = mx.fast.scaled_dot_product_attention(q, k, v, scale=128**-0.5, mask=mask)
            o = o.transpose(0, 2, 1, 3).reshape(b, size, -1) @ w[p + "self_attn.o_proj.weight"].T
            h = h + self.conv(o, d[:, :, 1], w[p + "attention_conv.base_kernel"][1])
            x = rms(h, w[p + "post_attention_layernorm.weight"])
            d = (x @ w[p + "mlp_conv.kernel_projection.weight"].T).reshape(b, size, 2, 2, 144)
            x = self.conv(x, d[:, :, 0], w[p + "mlp_conv.base_kernel"][0])
            x = nn.silu(x @ w[p + "mlp.gate_proj.weight"].T) * (x @ w[p + "mlp.up_proj.weight"].T)
            h = h + self.conv(x @ w[p + "mlp.down_proj.weight"].T, d[:, :, 1], w[p + "mlp_conv.base_kernel"][1])
        h = rms(h, self.w["norm.weight"])[:, 1:]
        return h, self.head(h.astype(mx.bfloat16)).astype(mx.float32)[..., :VOCAB]

    def candidates(self, h: mx.array, logits: mx.array):
        """Top-16 tokens [B, 7, 16], their raw head logits, and the 256-wide selector state."""
        tokens = mx.argpartition(-logits, TOPK - 1, axis=-1)[..., :TOPK]
        z = h @ self.w["candidate_selector.hidden_projection.weight"].T
        return tokens, mx.take_along_axis(logits, tokens, axis=-1), z

    def edges(self, previous: mx.array, z: mx.array, tokens: mx.array) -> mx.array:
        """Selector correction for each candidate after `previous`; shapes broadcast over leading axes."""
        pred = self.w["candidate_selector.predecessor_codebook"][previous].astype(mx.float32)
        succ = self.w["candidate_selector.successor_codebook"][tokens].astype(mx.float32)
        return ((pred * z)[..., None, :] * succ).sum(-1)

    def score_table(self, anchors: mx.array, tokens: mx.array, raw: mx.array, z: mx.array) -> mx.array:
        """Softcapped scores [B, 7, 16 predecessors, 16 candidates]; at depth 0 every predecessor is the anchor."""
        first = mx.broadcast_to(anchors[:, None, None], (anchors.shape[0], 1, TOPK)).astype(tokens.dtype)
        previous = mx.concatenate([first, tokens[:, :-1]], axis=1)
        s = raw[:, :, None] + self.edges(previous, z[:, :, None], tokens[:, :, None])
        return CAP * mx.tanh(s / CAP)


class DSpark:
    """The bundled DSpark drafter; the greedy or noise-perturbed chain."""

    def __init__(self, model):
        self.m = load_inkling2_dspark_model(TARGET).bind(model)
        self.head = model.lm_head

    def chain(self, anchors, positions, taps, noise=None, window: int = 1023):
        m, b, t = self.m, anchors.shape[0], taps.shape[0]
        h = mx.concatenate(
            [m._embed_fn(anchors[:, None]), mx.broadcast_to(m.mask_embed, (b, BLOCK - 1, 2304))], axis=1
        ).astype(mx.bfloat16)
        at = mx.arange(t)[None]
        seen = (at < positions[:, None]) & (at >= positions[:, None] - window)
        mask = mx.concatenate([seen, mx.ones((b, BLOCK), mx.bool_)], axis=1)[:, None, None]
        for layer in m.layers:
            a, x = layer.self_attn, layer.input_layernorm(h)
            ck, cv = a.project_context_kv(taps[None])
            ck = m.rope(a.k_norm_ctx(ck.reshape(1, t, a.n_kv_heads, 128)).transpose(0, 2, 1, 3), offset=0)
            cv = cv.reshape(1, t, a.n_kv_heads, 128).transpose(0, 2, 1, 3)
            q = a.q_norm(a.q_proj(x).reshape(b, BLOCK, a.n_heads, 128)).transpose(0, 2, 1, 3)
            k = a.k_norm(a.k_proj(x).reshape(b, BLOCK, a.n_kv_heads, 128)).transpose(0, 2, 1, 3)
            v = a.v_proj(x).reshape(b, BLOCK, a.n_kv_heads, 128).transpose(0, 2, 1, 3)
            k = mx.concatenate([mx.broadcast_to(ck, (b, *ck.shape[1:])), m.rope(k, offset=positions)], axis=2)
            v = mx.concatenate([mx.broadcast_to(cv, (b, *cv.shape[1:])), v], axis=2)
            o = mx.fast.scaled_dot_product_attention(m.rope(q, offset=positions), k, v, scale=a.scale, mask=mask)
            h = h + a.o_proj(o.transpose(0, 2, 1, 3).reshape(b, BLOCK, -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        h = m.norm(h)[:, 1:]
        base, head, prev, out = self.head(h), m.markov_head, anchors, []
        uids = list(range(b))
        head.prepare_block(h, taps[positions - 1][:, None], [1] * b, uids)
        for step in range(BLOCK - 1):
            s = head.apply_step_logits(base[:, step], prev)
            prev = mx.argmax(s if noise is None else s[:, :VOCAB] + noise[:, step], axis=-1)
            out.append(prev)
        head.forget(uids)
        return mx.stack(out, axis=1)


def target_choice(logits: mx.array, first: int, temperature: float) -> mx.array:
    """The target's token after each row; row 0 decides position `first`."""
    logits = logits.astype(mx.float32)[..., :VOCAB]
    if temperature:
        at = mx.arange(first, first + logits.shape[0])[:, None]
        logits = logits / temperature + gumbel(at, mx.arange(VOCAB)[None], mx)
    return mx.argmax(logits, axis=-1)


def generate(model, drafter: DFlash2, prompt: list[int], count: int, temperature: float):
    """Speculative decoding with the 7-token chain. Returns ids and the accepted count (with bonus) of each step."""
    cache, ids, steps = make_prompt_cache(model), list(prompt), []
    out = model.forward(mx.array([prompt]), cache, capture_layer_ids=TAPS)
    ids.append(int(target_choice(out.logits[0, -1:], len(prompt), temperature).item()))
    kv = drafter.context(mx.concatenate(out.hidden_states, axis=-1)[0], 0)
    while len(ids) < len(prompt) + count and ids[-1] != EOS:
        at, anchor = len(ids) - 1, mx.array([ids[-1]])
        h, logits = drafter.block(anchor, mx.array([at]), kv)
        tokens, raw, z = drafter.candidates(h, logits)
        table = drafter.score_table(anchor, tokens, raw, z)[0]
        if temperature:
            table = table + gumbel(mx.arange(at + 1, at + BLOCK)[:, None, None], tokens[0][:, None], mx) * temperature
        best, tokens, prev, chain = np.array(mx.argmax(table, axis=-1)), np.array(tokens[0]), 0, []
        for depth in range(BLOCK - 1):
            prev = best[depth, prev]
            chain.append(int(tokens[depth, prev]))
        out = model.forward(mx.array([[ids[-1], *chain]]), cache, capture_layer_ids=TAPS)
        choice = target_choice(out.logits[0], at + 1, temperature)
        taps = mx.concatenate(out.hidden_states, axis=-1)[0]
        mx.eval(choice, taps)
        choice, n = choice.tolist(), 0
        while n < BLOCK - 1 and chain[n] == choice[n]:
            n += 1
        assert model.mtp_partial_rollback(cache, n, BLOCK - 1)
        new = [*chain[:n], choice[n]]
        if EOS in new:
            new = new[: new.index(EOS) + 1]
        ids += new
        steps.append(len(new))
        kv = [
            (mx.concatenate([a, c], axis=2), mx.concatenate([b, d], axis=2))
            for (a, b), (c, d) in zip(kv, drafter.context(taps[: n + 1], at), strict=True)
        ]
        mx.eval(kv)
    return ids, steps
