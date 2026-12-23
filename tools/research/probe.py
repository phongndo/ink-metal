"""What does this model waste? Runs the original weights through oMLX's model code as a measuring instrument.

1. expert reads per verify window, across tokens and across loop passes
2. how often an early loop exit already predicts the final token
3. which experts carry no weight

Everything stays in RAM; only the summary is printed.
usage: ~/.cache/ink-metal/omlx-env/bin/python tools/research/probe.py [tokens per prompt]
"""

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.tokenizer_utils import load as load_tokenizer
from omlx.patches.inkling2 import apply_inkling2_patch

apply_inkling2_patch()
from omlx.patches.inkling2 import model as M  # noqa: E402 - needs the patch above

TARGET = Path.home() / ".cache/ink-metal/target"
EOS, VISITS, CORE, CORE_END, LAYERS = 200006, 48, 6, 18, 24
WINDOWS = (1, 2, 4, 6, 8, 12, 16)


class RouteLog:
    """Records every routing decision while `on`."""

    def __init__(self) -> None:
        self.on = False
        self.rows: list[tuple[mx.array, mx.array]] = []
        original = M.Inkling2MoE.route

        def route(moe, x, x32=None):
            experts, weights = original(moe, x, x32)
            if self.on:
                self.rows.append((experts, weights))
            return experts, weights

        M.Inkling2MoE.route = route

    def take(self) -> tuple[np.ndarray, np.ndarray]:
        experts = np.stack([np.array(e.reshape(-1, 8)) for e, _ in self.rows])
        weights = np.stack([np.array(w.reshape(-1, 8).astype(mx.float32)) for _, w in self.rows])
        self.rows = []
        return experts, weights


def load_target(dtype=None):
    """`dtype` replaces BF16 in the dense weights, and with them in the activations."""
    config = json.loads((TARGET / "config.json").read_text())
    config.pop("vision_config")
    model = M.Model(M.ModelArgs.from_dict(config))
    raw = mx.load(str(TARGET / "model-00001-of-00001.safetensors"))
    weights = {k: v for k, v in raw.items() if not k.startswith("model.visual")}
    weights = model.sanitize(weights)
    if dtype is not None:
        weights = {k: v.astype(dtype) if v.dtype == mx.bfloat16 else v for k, v in weights.items()}
    model.load_weights(list(weights.items()), strict=True)
    model.eval()
    mx.eval(model.parameters())
    return model


def visit(inner, idx, h, blocks, bank=None):
    layer = inner.layers[idx]
    tau = None if layer.sliding else layer.attn.log_tau(None, h.shape[1])
    return layer(h, blocks, cache=None, bank=bank, tau=tau)


def forward_with_exits(inner, ids, log: RouteLog) -> list[mx.array]:
    """Final hidden states when the loop stops after pass 1, 2 and 3. Logs the routes of the real path only."""
    h, blocks = inner.embed_norm(inner.embed(ids)), []
    log.on = True
    for idx in range(CORE):
        h = visit(inner, idx, h, blocks)
    prelude_h, prelude_blocks, bank, exits = h, list(blocks), None, []
    for loop_pass in range(3):
        h, blocks = prelude_h, list(prelude_blocks)
        for idx in range(CORE, CORE_END):
            h = visit(inner, idx, h, blocks, bank)
        bank = (blocks[len(prelude_blocks) + 1 :], M._unit_rms(h.astype(mx.float32)))
        log.on = loop_pass == 2
        tail_h, tail_blocks = h, list(blocks)
        for idx in range(CORE_END, LAYERS):
            tail_h = visit(inner, idx, tail_h, tail_blocks)
        exits.append(inner._readout(tail_h, tail_blocks))
        mx.eval(exits[-1], h)
        log.on = True
    log.on = False
    return exits


def greedy(model, prompt: list[int], count: int) -> list[int]:
    cache, out, x = make_prompt_cache(model), list(prompt), mx.array([prompt])
    for _ in range(count):
        token = int(mx.argmax(model(x, cache=cache)[0, -1]).item())
        out.append(token)
        if token == EOS:
            break
        x = mx.array([[token]])
    return out


def main() -> None:
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    log, model, tokenizer = RouteLog(), load_target(), load_tokenizer(TARGET)
    distinct: dict[int, list] = {w: [] for w in WINDOWS}
    shared, union, agree = [], [], []
    uses = np.zeros((LAYERS, 128))
    schedule = [idx for idx, _ in model.model._schedule]
    for name, text in json.loads(Path("bench/prompts.json").read_text()).items():
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True)
        ids = greedy(model, prompt, count)
        exits = forward_with_exits(model.model, mx.array([ids]), log)
        experts, _ = log.take()
        assert experts.shape[0] == VISITS
        experts = experts[:, len(prompt) :]
        length = experts.shape[1]
        for width in WINDOWS:
            for at in range(0, length - width, max(width, 4)):
                distinct[width].append([len(np.unique(experts[v, at : at + width])) for v in range(VISITS)])
        for core in range(CORE_END - CORE):
            for t in range(0, length, 3):
                a, b, c = (set(experts[CORE + core + 12 * p, t]) for p in range(3))
                shared.append((len(a & b), len(b & c), len(a & c)))
                union.append(len(a | b | c))
        for v, idx in enumerate(schedule):
            np.add.at(uses[idx], experts[v].ravel(), 1)
        logits = [np.array(model.lm_head(h)[0, len(prompt) :].astype(mx.float32)) for h in exits]
        final = logits[2].argmax(-1)
        top16 = np.argpartition(-logits[0], 16, axis=-1)[:, :16]
        agree.append(
            [
                (logits[0].argmax(-1) == final).mean(),
                (logits[1].argmax(-1) == final).mean(),
                (top16 == final[:, None]).any(1).mean(),
            ]
        )
        print(name, length, np.round(agree[-1], 3).tolist(), flush=True)
        mx.clear_cache()
    share = uses / uses.sum(1, keepdims=True)
    print("distinct experts per visit by window:", {w: round(float(np.mean(u)), 1) for w, u in distinct.items()})
    print(
        "shared of 8 between passes 1&2, 2&3, 1&3:", np.round(np.mean(shared, 0), 2), "union", np.mean(union).round(2)
    )
    print("agreement with the final token, pass 1, pass 2, pass 1 top 16:", np.round(np.mean(agree, 0), 4))
    print("experts never used, by layer:", (uses == 0).sum(1).tolist())
    print("experts under 0.1% of routes, by layer:", (share < 1e-3).sum(1).tolist())


if __name__ == "__main__":
    main()
