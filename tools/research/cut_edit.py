"""The cuts themselves: projections and experts in other formats, dropped routes, reused or skipped visits."""

import time
from collections.abc import Callable, Iterable
from pathlib import Path

import mlx.core as mx
import numpy as np
from cut_gptq import Moments, carrier, corrected, factor, moments
from cut_lib import (
    CORE_LAYERS,
    EXPERTS,
    FULL_LAYERS,
    FULL_ROWS,
    HIDDEN,
    LAYERS,
    OUT,
    SCHEDULE,
    SLIDING_ROWS,
    WINDOW,
    Hooks,
    Meter,
    Pace,
    dequantized,
    load_sets,
)
from cut_quant import BOOKS, affine, fake, narrow, nvfp4, pack, symmetric
from mlx_lm.tokenizer_utils import load as load_tokenizer
from probe import TARGET, M

Format = tuple[str, int, int]  # kind, bits, group size
A8, A6, A5, A4, A3 = (("affine", bits, 64) for bits in (8, 6, 5, 4, 3))
S8, S6, S5, S4, S3 = (("symmetric", bits, 32) for bits in (8, 6, 5, 4, 3))
NV4: Format = ("nvfp4", 4, 16)
NV3: Format = ("nvfp3", 3, 16)  # 3-bit codes that stand for four of NVFP4's magnitudes, with its block scales
ROW8: Format = ("symmetric", 8, 0)
KINDS = ("q", "k", "v", "r", "gate", "sink", "o")


def calibration_items() -> dict[str, dict]:
    """The calibration continuations, and parts of the corpus that the evaluation does not read."""
    corpus = load_tokenizer(TARGET).encode(Path("bench/corpus.txt").read_text()[20000:], add_special_tokens=False)
    parts = {f"corpus-{i}": corpus[i * 4000 : i * 4000 + 1500] for i in range(3)}
    sets = ["calibration", "extra"] if (OUT / "tokens-extra.json").exists() else ["calibration"]
    return load_sets(*sets) | {k: {"set": "corpus", "prompt": 1, "ids": v} for k, v in parts.items()}


def visits_of(layers: Iterable[int], passes: Iterable[int] = range(3)) -> list[int]:
    return [v for v, (layer, p) in enumerate(SCHEDULE) if layer in set(layers) and p in set(passes)]


class Edit:
    """Swaps weights of the loaded model in place and can put the originals back."""

    def __init__(self, model) -> None:
        self.model, self.saved = model, {}
        self.stats = dict(np.load(OUT / "stats.npz"))
        self.rounded: dict[tuple, mx.array] = {}  # quantized row ranges, kept while `cache` is on
        self.stacks: dict[tuple, object] = {}  # requantized experts, likewise
        self.cache = False
        self.moments: Moments = {}  # filled by `correct`: then quantizers absorb their error (see cut_gptq)

    def correct(self, kinds: Iterable[str]) -> None:
        self.moments |= moments(self.model, calibration_items(), kinds)

    def _set(self, owner, name: str, value) -> None:
        self.saved.setdefault((id(owner), name), (owner, name, getattr(owner, name)))
        setattr(owner, name, value)

    def _original(self, owner, name: str):
        saved = self.saved.get((id(owner), name))
        return getattr(owner, name) if saved is None else saved[2]

    def restore(self) -> None:
        for owner, name, value in self.saved.values():
            setattr(owner, name, value)
        self.saved = {}
        Hooks.clear()
        mx.clear_cache()

    def power(self, kind: str, layers: Iterable[int], passes: Iterable[int] = range(3)) -> mx.array:
        return mx.array(sum(self.stats[f"power/{kind}{v}"] for v in visits_of(layers, passes)))

    # Attention projections and the output head

    def projection(self, layer: int, formats: dict[str, Format], weighted: bool = True, search: bool = True) -> dict:
        """{module name: FP32 weight} of a layer's attention with some row ranges quantized."""
        attn, out = self.model.model.layers[layer].attn, {}
        if layer in FULL_LAYERS:
            modules = {"q_proj": FULL_ROWS, "k_proj": {"k": (0, None)}, "v_proj": {"v": (0, None)}}
        else:
            modules = {"in_proj": SLIDING_ROWS}
        for module, rows in (modules | {"o_proj": {"o": (0, None)}}).items():
            if not set(rows) & set(formats):
                continue
            weight, parts, prepared = self._original(getattr(attn, module), "weight"), [], {}
            for kind, (start, end) in rows.items():
                part = weight[start:end].astype(mx.float32)
                source = kind if kind in "kvo" else "q"
                key = (layer, kind, formats.get(kind), bool(self.moments))
                if key in self.rounded:
                    part = self.rounded[key]
                elif kind in formats and (h := self.moments.get((source, layer))) is not None:
                    prepared.setdefault(source, factor(h))
                    part = corrected(part, *formats[kind], h, prepared[source])[0]
                elif kind in formats:
                    power = self.power(source, [layer]) if weighted else None
                    part = fake(part, *formats[kind], power=power, search=search)
                if self.cache and kind in formats:
                    self.rounded[key] = part
                parts.append(part)
            out[module] = parts[0] if len(parts) == 1 else mx.concatenate(parts)
            mx.eval(out[module])
        return out

    def attention(self, layers: Iterable[int], formats: dict[str, Format], **how) -> None:
        for layer in layers:
            for module, weight in self.projection(layer, formats, **how).items():
                self._set(getattr(self.model.model.layers[layer].attn, module), "weight", weight)

    def head(self, fmt: Format, rerank: int = 0, weighted: bool = True) -> None:
        """Quantized output head. With `rerank`, the original rows recompute that many leading logits per token."""
        original = self.model.lm_head.weight
        coarse = fake(original, *fmt, power=mx.array(self.stats["power/head"]) if weighted else None)

        def logits(h):
            rough = (h.astype(mx.float32) @ coarse.T).astype(h.dtype)
            if not rerank:
                return rough
            top = mx.argpartition(-rough, rerank, axis=-1)[:, :rerank]
            exact = (original[top].astype(mx.float32) @ h[..., None].astype(mx.float32))[..., 0]
            return mx.put_along_axis(rough, top, exact.astype(rough.dtype), -1)

        Hooks.head = logits

    # Experts

    def _act_power(self, layer: int) -> mx.array:
        """Per expert, shrunk towards the layer's mean when the expert was rarely used in calibration."""
        uses, act = self.stats["uses"][layer][:, None], self.stats["act"][layer].astype(np.float32)
        mean = (uses * act).sum(0) / uses.sum()
        return mx.array((uses * act + 32 * mean) / (uses + 32))

    def requantized(self, layer: int, fmt: Format, passes: Iterable[int] = range(3), weighted: bool = True):
        """A new expert stack in another 3 or 4-bit format, from the current one."""
        kind, bits, group = fmt
        own = self._original(self.model.model.layers[layer].mlp, "experts")
        native = kind in BOOKS  # carried as NVFP4, whatever the codes' true width
        spec = {"mode": "nvfp4", "bits": 4, "group_size": 16}
        spec = spec if native else {"mode": "affine", "bits": bits, "group_size": group}
        new = M.Inkling2Experts(self.model.args.text, spec, spec)
        x_power, act_power = self.power("mlp", [layer], passes), self._act_power(layer)
        h = self.moments.get(("mlp", layer))
        prepared = None if h is None else factor(h)
        Pace.last = time.time()
        for name in ("w13", "w2"):
            packed, scales, extra = [], [], []
            for at in range(0, EXPERTS, 8):
                part = slice(at, at + 8)
                w, power = dequantized(getattr(own, name), part), x_power if name == "w13" else act_power[part]
                power = power if weighted else None
                if name == "w13" and h is not None:
                    rows = w.reshape(-1, w.shape[-1])
                    codes, scale, more = carrier(*corrected(rows, kind, bits, group, h, prepared), kind, bits)
                    codes, scale = codes.reshape(*w.shape[:2], -1), scale.reshape(*w.shape[:2], -1)
                    more = mx.repeat(more, w.shape[0]) if native else more.reshape(scale.shape)
                elif native:
                    codes, scale, more = nvfp4(w, power, book=BOOKS[kind])
                elif kind == "affine":
                    codes, scale, more = affine(w, bits, group, power)
                    codes, scale, more = pack(codes, bits), scale.astype(mx.bfloat16), more.astype(mx.bfloat16)
                else:
                    signed, scale = symmetric(w, bits, group, power)
                    codes = pack((signed.astype(mx.int16) + 2 ** (bits - 1)).astype(mx.uint8), bits)
                    scale, more = scale.astype(mx.bfloat16), (-(2.0 ** (bits - 1)) * scale).astype(mx.bfloat16)
                mx.eval(codes, scale, more)
                Pace.rest()
                packed.append(codes)
                scales.append(scale)
                extra.append(more)
            proj = getattr(new, name)
            proj.weight, proj.scales = mx.concatenate(packed), mx.concatenate(scales)
            setattr(proj, "global_scale" if native else "biases", mx.concatenate(extra))
            mx.eval(proj.parameters())
            mx.clear_cache()
        return new

    def experts(self, layers: Iterable[int], fmt: Format, **how) -> None:
        for layer in layers:
            stack = self.stacks.get((layer, fmt)) or self.requantized(layer, fmt, **how)
            if self.cache:
                self.stacks[layer, fmt] = stack
            self._set(self.model.model.layers[layer].mlp, "experts", stack)

    def experts_for(self, layers: Iterable[int], passes: Iterable[int], fmt: Format) -> None:
        """Another copy of the core experts, used only in these passes."""
        for layer in layers:
            stack = self.requantized(layer, fmt, passes)
            Hooks.experts |= dict.fromkeys(visits_of([layer], passes), stack)

    def narrow_scales(self, layers: Iterable[int]) -> float:
        """Gives NVFP4 experts 4-bit block scales. Not undone by `restore`: two copies would not fit in RAM.
        Returns the share of blocks whose codes changed."""
        changed = []
        for layer in layers:
            for proj in (self.model.model.layers[layer].mlp.experts[n] for n in ("w13", "w2")):
                parts = [narrow(proj.weight[i : i + 8], proj.scales[i : i + 8]) for i in range(0, EXPERTS, 8)]
                mx.eval(parts)
                weight, scales = (mx.concatenate(p) for p in zip(*parts, strict=True))
                changed.append(mx.mean(scales != proj.scales).item())
                proj.weight, proj.scales = weight, scales
                mx.eval(weight, scales)
                del parts, weight, scales
                mx.clear_cache()
        return float(np.mean(changed))

    def close_units(self, layers: Iterable[int], share: float) -> None:
        """Zeroes the hidden units of each expert that carry the least output power, `share` of them."""
        for layer in layers:
            experts = self.model.model.layers[layer].mlp.experts
            power = mx.concatenate(
                [mx.square(dequantized(experts.w2, slice(at, at + 16))).sum(1) for at in range(0, EXPERTS, 16)]
            )
            power = np.array(power * mx.array(self.stats["unit"][layer].astype(np.float32)))
            closed = np.zeros_like(power, dtype=bool)
            np.put_along_axis(closed, np.argsort(power, -1)[:, : int(share * power.shape[1])], True, -1)
            # E2M1 code 0 is 0.0, so clearing a nibble removes the unit from w2; MXFP8 code 0 likewise.
            bits = experts.w2.bits
            ones = mx.array(np.where(closed, 0, 2**bits - 1).astype(np.uint8))
            mask = pack(ones, bits)[:, None]
            w2 = M.ExpertProj(EXPERTS, 1, 32, {"mode": experts.w2.mode, "bits": bits, "group_size": 32 // (8 // bits)})
            w2.weight, w2.scales = experts.w2.weight & mask, experts.w2.scales
            if experts.w2.mode == "nvfp4":
                w2.global_scale = experts.w2.global_scale
            mx.eval(w2.parameters())
            self._set(experts, "w2", w2)


# Routes. A hook gets the visit, the experts [rows, 8] and their weights (which sum to 8 in each row).


def _finish(weights: mx.array, keep: mx.array, renormalise: bool) -> mx.array:
    kept = weights * keep
    return kept * (8.0 / mx.maximum(kept.sum(-1, keepdims=True), 1e-9)) if renormalise else kept


def drop_below(share: float, renormalise: bool = False, visits: Iterable[int] = range(48)) -> Callable:
    chosen = set(visits)

    def route(visit, experts, weights):
        if visit not in chosen:
            return experts, weights
        keep = (weights >= 8 * share) | (weights == weights.max(-1, keepdims=True))
        return experts, _finish(weights, keep, renormalise)

    return route


def keep_ranks(count: int, renormalise: bool = False, visits: Iterable[int] = range(48)) -> Callable:
    chosen = set(visits)

    def route(visit, experts, weights):
        if visit not in chosen:
            return experts, weights
        rank = mx.argsort(mx.argsort(-weights, -1), -1)
        return experts, _finish(weights, rank < count, renormalise)

    return route


def window_scores(experts: mx.array, weights: mx.array) -> tuple[mx.array, mx.array]:
    """Each window's summed `weights` per expert, and the window of each row."""
    rows = experts.shape[0]
    window = mx.arange(rows)[:, None] // WINDOW
    return mx.zeros((rows // WINDOW, EXPERTS)).at[window, experts].add(weights), window


def drop_window(
    share: float,
    renormalise: bool = False,
    visits: Iterable[int] = range(48),
    scale: np.ndarray | None = None,
    squared: bool = False,
    means: list[mx.array] | None = None,
) -> Callable:
    """Skips an expert for a whole verify window when all of its rows together want it less than `share`.

    A row's want is its route weight (1 = the token's whole mix), times the expert's typical output size if `scale`
    [layers, experts] is given; `squared` adds up squares and compares their root. A row always keeps its first route.
    `means` [layers][experts, columns] answers for the skipped routes with the expert's average output.
    """
    chosen, dropped = set(visits), {}

    def route(visit, experts, weights):
        dropped[visit] = None
        if visit not in chosen:
            return experts, weights
        want = weights / 8 if scale is None else weights / 8 * mx.array(scale[SCHEDULE[visit][0]])[experts]
        score, window = window_scores(experts, mx.square(want) if squared else want)
        keep = score[window, experts] >= (share**2 if squared else share)
        keep = keep | (weights == weights.max(-1, keepdims=True))
        dropped[visit] = (experts, weights * ~keep)
        return experts, _finish(weights, keep, renormalise)

    def mlp_out(visit, z, w):
        if means is None or dropped[visit] is None:
            return z, w
        experts, missing = dropped[visit]
        fill = (means[SCHEDULE[visit][0]][experts] * missing[..., None]).sum(-2)
        y = M.moe_sum(z, w) + fill.reshape(*w.shape[:-1], HIDDEN)
        return y[..., None, :].astype(mx.bfloat16), mx.ones((*y.shape[:-1], 1))

    if means is not None:
        Hooks.mlp_out = mlp_out
    return route


def output_means(model) -> list[mx.array]:
    """Average output of each expert per unit of route weight, [experts, columns] for each layer, weighted as the
    squared error of a dropped route is. Prints the share of the output power that the average explains."""
    total = [mx.zeros((EXPERTS, HIDDEN)) for _ in range(LAYERS)]
    mass, power = [mx.zeros((EXPERTS,)) for _ in range(LAYERS)], [mx.zeros((EXPERTS,)) for _ in range(LAYERS)]
    routes: dict[int, tuple[mx.array, mx.array]] = {}
    items = calibration_items()
    meter = Meter(model, items)

    def route(visit, experts, weights):
        routes[visit] = experts, weights
        return experts, weights

    for names in meter.batches:
        length = meter.width(names)
        live = mx.array([[t < len(items[n]["ids"]) for t in range(length)] for n in names]).reshape(-1, 1)

        def mlp_out(visit, z, w, live=live):
            layer, (experts, weights) = SCHEDULE[visit][0], routes[visit]
            weights = weights * live
            # w holds the route weight times NVFP4's tensor scale, so z * w is the weighted output.
            out = z.reshape(-1, 8, HIDDEN).astype(mx.float32) * (w.reshape(-1, 8) * live)[..., None]
            total[layer] = total[layer].at[experts].add(out * weights[..., None])
            mass[layer] = mass[layer].at[experts].add(mx.square(weights))
            power[layer] = power[layer].at[experts].add(mx.square(out).sum(-1))
            mx.eval(total[layer], mass[layer], power[layer])
            return z, w

        Hooks.route, Hooks.mlp_out = route, mlp_out
        meter.hidden(names)
        mx.clear_cache()
    Hooks.clear()
    # The extra mass shrinks the average of rarely used experts towards zero.
    means = [t / (m + 4.0)[:, None] for t, m in zip(total, mass, strict=True)]
    explained = [
        (((2 * t * a).sum() - (mx.square(a).sum(-1) * m).sum()) / p.sum()).item()
        for t, a, m, p in zip(total, means, mass, power, strict=True)
    ]
    print("share of expert output power explained by each expert's average:", np.round(explained, 3).tolist())
    return means


def cap_window(count: int, renormalise: bool = False, visits: Iterable[int] = range(48)) -> Callable:
    """Reads at most `count` experts per window: those with the largest summed weight."""
    chosen = set(visits)

    def route(visit, experts, weights):
        if visit not in chosen:
            return experts, weights
        score, window = window_scores(experts, weights / 8)
        rank = mx.argsort(mx.argsort(-score, -1), -1)
        return experts, _finish(weights, rank[window, experts] < count, renormalise)

    return route


def swap_window(margin: float, visits: Iterable[int] = range(48), rounds: int = 16) -> Callable:
    """Shrinks the set of experts that a verify window reads by swapping routes instead of dropping them.

    Repeatedly removes the expert that the window can best spare. Each row that uses it takes its best unused expert of
    the set instead, whose score + bias may lie at most `margin` below that of the row's original choice.
    """
    chosen = set(visits)

    def choose(visit, logits, bias, scale):
        if visit not in chosen:
            return M.kernels.route_topk(logits, bias, 8, scale)
        scores = mx.sigmoid(logits)
        key = (scores + bias).reshape(-1, WINDOW, EXPERTS)
        codes = mx.arange(EXPERTS)
        rank = mx.argsort(mx.argsort(-key, -1), -1)
        used = rank < 8
        first = mx.where(used, key, 0)  # the score of the expert that this route had at the start
        alive = used.any(1)
        for _ in range(rounds):
            spare = mx.where(alive[:, None] & ~used, key, -mx.inf)
            loss = mx.where(used, first - spare.max(-1, keepdims=True), -mx.inf).max(1)
            loss = mx.where(alive, loss, mx.inf)
            gone = (codes == mx.argmin(loss, -1, keepdims=True)) & (loss.min(-1, keepdims=True) <= margin)
            moved = used & gone[:, None]
            new = (codes == mx.argmax(spare, -1, keepdims=True)) & moved.any(-1, keepdims=True)
            first = mx.where(new, mx.where(moved, first, 0).sum(-1, keepdims=True), first)
            used, alive = (used & ~moved) | new, alive & ~gone
        experts = mx.argpartition(-mx.where(used, key, -mx.inf), 7, -1)[..., :8].reshape(-1, 8).astype(mx.uint32)
        weights = mx.take_along_axis(scores, experts, -1)
        return experts, weights * (scale / weights.sum(-1, keepdims=True))

    return choose


def chain(*routes: Callable) -> Callable:
    def route(visit, experts, weights):
        for step in routes:
            experts, weights = step(visit, experts, weights)
        return experts, weights

    return route


# Loop cuts


def reuse_mlp(visits: Iterable[int], limit: float | None = None) -> None:
    """These visits answer with the previous pass's expert output: always, or only for tokens whose MLP input moved
    by less than `limit` relative to its size."""
    chosen, inputs, outputs, same = set(visits), {}, {}, {}

    def tap(visit, kind, x):
        if kind != "mlp" or SCHEDULE[visit][0] not in CORE_LAYERS:
            return
        layer, now = SCHEDULE[visit][0], x.reshape(-1, HIDDEN).astype(mx.float32)
        if visit in chosen:
            moved = mx.square(now - inputs[layer]).sum(-1) / mx.maximum(mx.square(now).sum(-1), 1e-9)
            same[visit] = mx.ones_like(moved) > 0 if limit is None else moved < limit**2
        inputs[layer] = now

    def route(visit, experts, weights):
        return experts, weights * ~same[visit][:, None] if visit in chosen else weights

    def mlp_out(visit, z, w):
        layer = SCHEDULE[visit][0]
        if layer not in CORE_LAYERS:
            return z, w
        y = M.moe_sum(z, w)
        if visit in chosen:
            y = mx.where(same[visit].reshape(*y.shape[:-1], 1), outputs[layer], y)
        outputs[layer] = y
        return y[..., None, :].astype(mx.bfloat16), mx.ones((*y.shape[:-1], 1))

    Hooks.tap, Hooks.route, Hooks.mlp_out = tap, route, mlp_out


def reuse_attention(visits: Iterable[int]) -> None:
    """These visits answer with the previous pass's attention output."""
    chosen, outputs = set(visits), {}

    def attn_out(visit, a):
        layer = SCHEDULE[visit][0]
        a = outputs[layer] if visit in chosen else a
        outputs[layer] = a
        return a

    Hooks.attn_out = attn_out


def output_sizes(stats: dict, model) -> np.ndarray:
    """[layers, experts]: RMS size of an expert's output on calibration text, relative to its layer's mean."""
    out = np.ones((LAYERS, EXPERTS), np.float32)
    for layer in range(LAYERS):
        w2 = model.model.layers[layer].mlp.experts.w2
        norms = mx.concatenate([mx.square(dequantized(w2, slice(at, at + 16))).sum(1) for at in range(0, EXPERTS, 16)])
        size = np.sqrt((np.array(norms) * stats["act"][layer]).sum(-1))
        used = stats["uses"][layer] >= 8
        out[layer] = np.where(used, size / size[used].mean(), 1.0)
    return out
