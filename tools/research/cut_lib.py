"""Shared harness of the pruning study: prompts, reference distributions, hooks into the MLX model, and the byte count.

A variant is a change to the loaded model (weights swapped in place) or to `Hooks` (routes, skipped visits, other
weights for one visit). `Meter.measure` teacher-forces it on the reference continuations and compares it with the stored
reference: KL(original || variant) over the reference's top 256 tokens plus one bucket for the rest.

Small results go to $CUT_DIR. Weights and activations stay in RAM.
"""

import json
import os
import time
from collections.abc import Callable
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import make_prompt_cache
from probe import CORE, CORE_END, EOS, LAYERS, M

OUT = Path(os.environ["CUT_DIR"])
TOP, WINDOW, EXPERTS, HIDDEN = 256, 8, 128, 2304
CORE_LAYERS = range(CORE, CORE_END)
# (layer, pass) of each of the 48 visits.
SCHEDULE = (
    [(i, 0) for i in range(CORE)]
    + [(i, p) for p in range(3) for i in CORE_LAYERS]
    + [(i, 0) for i in range(CORE_END, LAYERS)]
)
FULL_LAYERS = (5, 11, 17, 23)
# Row ranges of each projection inside the stacked matrices of oMLX's layout.
SLIDING_ROWS = {
    "q": (0, 3072),
    "k": (3072, 4096),
    "v": (4096, 5120),
    "r": (5120, 5504),
    "gate": (5504, 8576),
    "sink": (8576, 8600),
}
FULL_ROWS = {"q": (0, 3072), "r": (3072, 3456), "gate": (3456, 6528), "sink": (6528, 6552)}
PROJ_ROWS = {"q": 3072, "k": 1024, "v": 1024, "r": 384, "gate": 3072, "sink": 24, "o": 2304}
PROJ_COLS = {name: 3072 if name == "o" else HIDDEN for name in PROJ_ROWS}
EXPERT_PARAMS = 2304 * 2304 + 2304 * 1152
VOCAB = 201024
MEMORY_LIMIT = 38e9


class Hooks:
    """What the patched model consults. Inactive while generating."""

    on = False
    visit = -1
    route: Callable | None = None  # (visit, experts, weights) -> (experts, weights)
    choose: Callable | None = None  # (visit, router logits, bias, scale) -> (experts, weights), instead of the top 8
    skip_attn: set[int] = set()  # noqa: RUF012 - one global instance, reset by clear()
    skip_mlp: set[int] = set()  # noqa: RUF012
    experts: dict[int, object] = {}  # noqa: RUF012 - other expert weights for one visit
    linears: dict[tuple[int, str], mx.array] = {}  # noqa: RUF012 - other projection weights, by (visit, module)
    mlp_out: Callable | None = None  # (visit, z, w) -> (z, w)
    attn_out: Callable | None = None  # (visit, output) -> output
    head: Callable | None = None  # hidden -> logits before the soft cap
    tap: Callable | None = None  # (visit, kind, x) for calibration
    routes: list = []  # noqa: RUF012

    @classmethod
    def clear(cls) -> None:
        cls.route = cls.choose = cls.mlp_out = cls.attn_out = cls.head = cls.tap = None
        cls.skip_attn, cls.skip_mlp, cls.experts, cls.linears, cls.routes = set(), set(), {}, {}, []


class Pace:
    """Rests in proportion to the work just done. A steady lower load keeps the chip below the guard's limit; without
    it the guard stops the job at 88 C and waits for 60 C, which takes longer in all."""

    last = time.time()
    ratio = 0.6

    @classmethod
    def rest(cls, ratio: float | None = None) -> None:
        time.sleep(min((ratio or cls.ratio) * (time.time() - cls.last), 3.0))
        cls.last = time.time()


def check_memory() -> None:
    """Stops the job before it could push the Mac into swap."""
    if mx.get_peak_memory() > MEMORY_LIMIT:
        raise SystemExit(f"stopped: used {mx.get_peak_memory() / 1e9:.1f} GB")


def _install() -> None:
    layer_call, route, unreduced = M.Inkling2Layer.__call__, M.Inkling2MoE.route, M.Inkling2MoE.unreduced
    project, output = M.Inkling2Attention.project, M.Inkling2Attention.output

    def new_layer(self, h, *args, **kwargs):
        if not Hooks.on:
            return layer_call(self, h, *args, **kwargs)
        Hooks.visit += 1
        out = layer_call(self, h, *args, **kwargs)
        # One visit at a time, so that a long prompt never holds more than one visit's activations.
        mx.eval(out)
        check_memory()
        return out

    def new_route(self, x, x32=None):
        if Hooks.on and Hooks.choose:
            logits = M._row_matmul(x.astype(mx.float32) if x32 is None else x32, self.router_weight.T)
            experts, weights = Hooks.choose(Hooks.visit, logits, self.router_bias, self.route_scale)
        else:
            experts, weights = route(self, x, x32)
        if Hooks.on:
            if Hooks.route:
                experts, weights = Hooks.route(Hooks.visit, experts, weights)
            Hooks.routes.append((experts, weights))
        return experts, weights

    def new_unreduced(self, x, x32=None, sorted_rows=False):
        if not Hooks.on:
            return unreduced(self, x, x32, sorted_rows)
        if Hooks.tap:
            Hooks.tap(Hooks.visit, "mlp", x)
        if Hooks.visit in Hooks.skip_mlp:
            rows = x.size // HIDDEN
            Hooks.routes.append((mx.zeros((rows, 8), mx.uint32), mx.zeros((rows, 8))))
            z, w = mx.zeros((*x.shape[:-1], 1, HIDDEN), x.dtype), mx.zeros((*x.shape[:-1], 1))
        else:
            own, other = self.experts, Hooks.experts.get(Hooks.visit)
            if other is not None:
                self.experts = other
            z, w = unreduced(self, x, x32, False)[:2]
            if other is not None:
                self.experts = own
        if Hooks.mlp_out:
            z, w = Hooks.mlp_out(Hooks.visit, z, w)
        return (z, w, None) if sorted_rows else (z, w)

    def swapped(self, call, *args):
        names = [n for v, n in Hooks.linears if v == Hooks.visit and n in self]
        own = {n: getattr(self, n).weight for n in names}
        for n in names:
            getattr(self, n).weight = Hooks.linears[Hooks.visit, n]
        out = call(self, *args)
        for n in names:
            getattr(self, n).weight = own[n]
        return out

    def new_project(self, xq, xk, xv, *args):
        if Hooks.on and Hooks.tap:
            for kind, x in (("q", xq), ("k", xq if xk is None else xk), ("v", xq if xv is None else xv)):
                Hooks.tap(Hooks.visit, kind, x)
        return swapped(self, project, xq, xk, xv, *args) if Hooks.on else project(self, xq, xk, xv, *args)

    def new_output(self, out, gate):
        if not Hooks.on:
            return output(self, out, gate)
        if Hooks.visit in Hooks.skip_attn:
            return mx.zeros((out.shape[0], out.shape[2], HIDDEN), out.dtype)
        if Hooks.tap:
            Hooks.tap(Hooks.visit, "o", M.kernels.output_gate(out, gate))
        a = swapped(self, output, out, gate)
        return Hooks.attn_out(Hooks.visit, a) if Hooks.attn_out else a

    def dense(weight, x):
        # Changed projections are kept in FP32: rounding them to BF16 would add an error of 8-bit size.
        if weight.dtype == mx.float32:
            return (x.astype(mx.float32) @ weight.T).astype(x.dtype)
        return x @ weight.T

    M.Inkling2Layer.__call__ = new_layer
    M.Inkling2MoE.route, M.Inkling2MoE.unreduced = new_route, new_unreduced
    M.Inkling2Attention.project, M.Inkling2Attention.output = new_project, new_output
    M._dense = dense


_install()
mx.set_cache_limit(2 << 30)


def encode(tokenizer, prompts) -> dict[str, list[int]]:
    return {
        name: tokenizer.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True, reasoning_effort=effort, tokenize=True
        )
        for name, (effort, messages, tools) in prompts.items()
    }


def generate(model, prompt: list[int], count: int, seed: int | None) -> list[int]:
    """Greedy when `seed` is None, else sampled at temperature 1."""
    cache, out = make_prompt_cache(model), list(prompt)
    for at in range(0, len(prompt) - 1, 512):
        mx.eval(model(mx.array([prompt[at : min(at + 512, len(prompt) - 1)]]), cache=cache)[0, -1])
        check_memory()
        mx.clear_cache()
    x, Pace.last = mx.array([prompt[-1:]]), time.time()
    key = None if seed is None else mx.random.key(seed)
    for _ in range(count):
        logits = model(x, cache=cache)[0, -1]
        if key is None:
            token = int(mx.argmax(logits).item())
        else:
            key, use = mx.random.split(key)
            token = int(mx.random.categorical(logits, key=use).item())
        out.append(token)
        if token == EOS:
            break
        if len(out) % 32 == 0:
            Pace.rest()
        x = mx.array([[token]])
    return out


def dequantized(proj, experts: slice) -> mx.array:
    """FP32 weights [experts, rows, columns] of a stacked expert projection."""
    w = mx.dequantize(
        proj.weight[experts],
        proj.scales[experts],
        proj.get("biases")[experts] if proj.mode == "affine" else None,
        group_size=proj.group_size,
        bits=proj.bits,
        mode=proj.mode,
        dtype=mx.float32,
    )
    return w * (proj.global_scale[experts] / 2688.0)[:, None, None] if proj.mode == "nvfp4" else w


def load_sets(*names: str) -> dict[str, dict]:
    """{prompt name: {"set", "prompt" (its length), "ids"}} of the stored continuations. "eval/3" takes every third."""
    out = {}
    for name in names:
        base, _, every = name.partition("/")
        entries = json.loads((OUT / f"tokens-{base}.json").read_text())
        out |= {key: entries[key] | {"set": base} for key in list(entries)[:: int(every or 1)]}
    return out


def _batches(items: dict[str, dict], size: int, tokens: int) -> list[list[str]]:
    """Prompts of similar length together, padded on the right (the model is causal)."""
    out: list[list[str]] = []
    for name in sorted(items, key=lambda n: len(items[n]["ids"])):
        length = len(items[name]["ids"])
        if out and len(out[-1]) < size and (len(out[-1]) + 1) * length <= tokens:
            out[-1].append(name)
        else:
            out.append([name])
    return out


class Meter:
    def __init__(self, model, items: dict[str, dict], batch: int = 4, tokens: int = 2400) -> None:
        self.model, self.items = model, items
        self.batches = _batches(items, batch, tokens)
        self.reference: dict[str, tuple[mx.array, ...]] = {}

    def width(self, names: list[str]) -> int:
        """Padded length of a batch, a whole number of verify windows."""
        length = max(len(self.items[n]["ids"]) for n in names)
        return length + -length % WINDOW

    def hidden(self, names: list[str]) -> tuple[mx.array, list[tuple[mx.array, mx.array]], int]:
        """Final hidden states and the routes of every visit."""
        length = self.width(names)
        ids = mx.array([self.items[n]["ids"] + [0] * (length - len(self.items[n]["ids"])) for n in names])
        Hooks.on, Hooks.visit, Hooks.routes = True, -1, []
        h = self.model.model(ids, None, None, capture={})
        Hooks.on = False
        routes, Hooks.routes = Hooks.routes, []
        return h, routes, length

    def log_probs(self, h: mx.array) -> mx.array:
        raw = Hooks.head(h) if Hooks.head else M._linear(self.model.lm_head, h)
        logits = M._logit_tail(raw, self.model._softcap, self.model._vocab_bias)
        return logits - mx.logsumexp(logits, axis=-1, keepdims=True)

    def span(self, name: str) -> tuple[int, int]:
        """Positions whose next token belongs to the continuation."""
        return self.items[name]["prompt"] - 1, len(self.items[name]["ids"]) - 1

    def targets(self, name: str) -> mx.array:
        start, end = self.span(name)
        return mx.array(self.items[name]["ids"][start + 1 : end + 1])[:, None]

    def make_reference(self) -> dict[str, tuple[np.ndarray, ...]]:
        out = {}
        for names in self.batches:
            h, _, _ = self.hidden(names)
            for i, name in enumerate(names):
                start, end = self.span(name)
                lp = self.log_probs(h[i, start:end])
                top = mx.argpartition(-lp, TOP, axis=-1)[:, :TOP].astype(mx.uint32)
                best = mx.take_along_axis(lp, top, -1)
                rest = mx.logsumexp(mx.put_along_axis(lp, top, mx.array(-mx.inf), -1), -1)
                target = mx.take_along_axis(lp, self.targets(name), -1)[:, 0]
                parts = (top, best, rest, target, mx.argmax(lp, -1))
                mx.eval(parts)
                out[name] = tuple(np.array(p) for p in parts)
        return out

    def load_reference(self, path: Path = OUT / "reference.npz") -> None:
        data = np.load(path)
        self.reference = {n: tuple(mx.array(data[f"{n}/{i}"]) for i in range(5)) for n in self.items}

    def compare(self, name: str, h: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """Per position: KL(original || variant), same top token, change of the target's -log p."""
        top, best, rest, target, first = self.reference[name]
        lp = self.log_probs(h)
        mine = mx.take_along_axis(lp, top, -1)
        others = mx.logsumexp(mx.put_along_axis(lp, top, mx.array(-mx.inf), -1), -1)
        kl = mx.sum(mx.exp(best) * (best - mine), -1) + mx.exp(rest) * (rest - others)
        nll = target - mx.take_along_axis(lp, self.targets(name), -1)[:, 0]
        return kl, mx.argmax(lp, -1) == first, nll

    def measure(self, label: str, log: str = "results.jsonl", quiet: bool = False, **info) -> dict:
        begin = time.time()
        rows, reads, kept, every = {}, [], [], []
        Pace.last = begin
        for names in self.batches:
            Pace.rest()
            h, routes, length = self.hidden(names)
            parts = {n: self.compare(n, h[i, slice(*self.span(n))]) for i, n in enumerate(names)}
            experts, weights = mx.stack([e for e, _ in routes]), mx.stack([w for _, w in routes])
            mx.eval(parts, experts, weights)
            shape = (len(routes), len(names), length, 8)
            e, used = np.array(experts).reshape(shape), np.array(weights).reshape(shape) > 0
            for i, n in enumerate(names):
                kl, same, nll = (np.array(p) for p in parts[n])
                every.append(kl)
                rows[n] = [len(kl), float(kl.sum()), int(same.sum()), float(nll.sum())]
                start, end = self.span(n)
                kept.append(used[:, i, start:end].sum(-1))
                start += -start % WINDOW
                reads.append(distinct(e[:, i, start:end], used[:, i, start:end]))
        kls = np.concatenate(every)
        windows = sum(len(r[0]) for r in reads)
        result = {
            "label": label,
            **summary(list(rows.values())),
            "p99": float(np.percentile(kls, 99)),
            "reads": (sum(r.sum(1) for r in reads) / windows).round(3).tolist(),
            "kept": np.concatenate(kept, 1).mean(1).round(3).tolist(),
            "rows": rows,
            "seconds": round(time.time() - begin, 1),
            "peak_gb": round(mx.get_peak_memory() / 1e9, 1),
            **info,
        }
        with (OUT / log).open("a") as f:
            f.write(json.dumps(result) + "\n")
        if not quiet:
            print(describe(result), flush=True)
        mx.clear_cache()
        return result


def distinct(experts: np.ndarray, used: np.ndarray) -> np.ndarray:
    """[visits, windows]: distinct experts read by each aligned window of 8 tokens."""
    windows = experts.shape[1] // WINDOW
    seen = np.zeros((experts.shape[0], windows, EXPERTS), bool)
    v, t, k = np.nonzero(used[:, : windows * WINDOW])
    seen[v, t // WINDOW, experts[v, t, k]] = True
    return seen.sum(-1)


def summary(rows: list, draws: int = 2000) -> dict:
    """Token-weighted means with a 95% bootstrap interval over prompts."""
    data = np.array(rows, float)
    n, kl, same, nll = data.T
    pick = np.random.default_rng(0).integers(0, len(data), (draws, len(data)))
    boot = kl[pick].sum(1) / n[pick].sum(1)
    top = same[pick].sum(1) / n[pick].sum(1)
    return {
        "tokens": int(n.sum()),
        "kl": float(kl.sum() / n.sum()),
        "kl_ci": np.percentile(boot, [2.5, 97.5]).round(5).tolist(),
        "top1": float(same.sum() / n.sum()),
        "top1_ci": np.percentile(top, [2.5, 97.5]).round(4).tolist(),
        "ppl": float(np.exp(nll.sum() / n.sum()) - 1),
    }


def describe(r: dict) -> str:
    return (
        f"{r['label']:44s} KL {r['kl']:.4f} [{r['kl_ci'][0]:.4f},{r['kl_ci'][1]:.4f}] p99 {r['p99']:.3f} "
        f"top1 {100 * r['top1']:.2f}% ppl {100 * r['ppl']:+.2f}% routes {np.mean(r['kept']):.2f} "
        f"reads {np.mean(r['reads']):.2f} {r['seconds']}s {r['peak_gb']}GB"
    )
