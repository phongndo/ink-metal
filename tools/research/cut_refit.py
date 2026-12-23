"""Requantizes experts one by one with error correction (GPTQ), each from the tokens that the router sends it.

An expert sees 1/16 of the tokens, so its input moments are shrunk towards those of its layer. The three passes of a
looped layer are pooled. w2 is corrected on the activations that the new w13 produces; before that, a ridge regression
lets it absorb what w13 now gets wrong.
"""

import time
from collections.abc import Iterable
from dataclasses import dataclass

import mlx.core as mx
import numpy as np
from cut_gptq import BLOCK, BLOCKS, DAMP, carrier
from cut_lib import EXPERTS, HIDDEN, SCHEDULE, Hooks, Meter, Pace, dequantized
from cut_quant import BOOKS, NVFP4_DENOMINATOR, affine, e4m3_value, nvfp4, symmetric
from probe import M

BATCH, SHRINK, MOST = 8, 400.0, 6000


class Tokens:
    """What each chosen layer's experts were given on calibration text, all passes together."""

    def __init__(self, model, items: dict, layers: Iterable[int]) -> None:
        self.x: dict[int, mx.array] = {}
        self.experts: dict[int, np.ndarray] = {}
        self.weights: dict[int, np.ndarray] = {}
        chosen, meter = set(layers), Meter(model, items)
        x, experts, weights = ({layer: [] for layer in chosen} for _ in range(3))
        Pace.last = time.time()
        for names in meter.batches:
            Pace.rest()
            length = meter.width(names)
            live = np.array([[t < len(items[n]["ids"]) for t in range(length)] for n in names]).reshape(-1)
            rows = mx.array(np.flatnonzero(live))

            def tap(visit, kind, value, rows=rows):
                if kind == "mlp" and SCHEDULE[visit][0] in chosen:
                    kept = value.reshape(-1, HIDDEN)[rows]
                    mx.eval(kept)
                    x[SCHEDULE[visit][0]].append(kept)

            def route(visit, chosen_experts, share, rows=rows):
                if SCHEDULE[visit][0] in chosen:
                    experts[SCHEDULE[visit][0]].append(np.array(chosen_experts[rows]))
                    weights[SCHEDULE[visit][0]].append(np.array(share[rows]))
                return chosen_experts, share

            Hooks.tap, Hooks.route = tap, route
            meter.hidden(names)
            mx.clear_cache()
        Hooks.clear()
        for layer in chosen:
            self.x[layer] = mx.concatenate(x[layer])
            mx.eval(self.x[layer])
            self.experts[layer], self.weights[layer] = np.concatenate(experts[layer]), np.concatenate(weights[layer])
            x[layer] = []

    def of(self, layer: int, expert: int, held: bool = False) -> tuple[mx.array, mx.array]:
        """The rows routed to one expert, and their route weights relative to its RMS weight. Every fifth stretch of 64
        rows is held out."""
        rows, slots = np.nonzero(self.experts[layer] == expert)
        mine = (rows // 64 % 5 == 0) == held
        rows, slots = rows[mine], slots[mine]
        if len(rows) > MOST:
            pick = np.random.default_rng(expert).choice(len(rows), MOST, replace=False)
            rows, slots = rows[pick], slots[pick]
        w = self.weights[layer][rows, slots]
        w = w / max(float(np.sqrt((w**2).mean())) if len(w) else 1.0, 1e-6)
        return self.x[layer][mx.array(rows)].astype(mx.float32), mx.array(w.astype(np.float32))[:, None]


def shrunk(rows: mx.array, prior: mx.array) -> mx.array:
    """Mean of x x^T over the rows and SHRINK imaginary rows of the prior, whose size is matched to the rows'."""
    count = rows.shape[0]
    if not count:
        return prior
    own = rows.T @ rows
    size = mx.trace(own) / count / mx.trace(prior)
    return (own + SHRINK * size * prior) / (count + SHRINK)


def factors(h: mx.array) -> tuple[mx.array, mx.array]:
    """cut_gptq.factor for a stack [experts, columns, columns]."""
    power = mx.diagonal(h, axis1=-2, axis2=-1)
    order = mx.argsort(-power, -1)
    h = mx.take_along_axis(mx.take_along_axis(h, order[:, :, None], 1), order[:, None, :], 2)
    h = h / power.mean(-1)[:, None, None] + DAMP * mx.eye(h.shape[-1])
    low = mx.linalg.cholesky(h[:, ::-1, ::-1], stream=mx.cpu)
    upper = mx.linalg.tri_inv(low, stream=mx.cpu)[:, ::-1, ::-1]
    mx.eval(order, upper)
    return order, upper


def stacked(
    w: mx.array, fmt: tuple[str, int, int], h: mx.array, correct: bool = True
) -> tuple[mx.array, tuple[mx.array, ...]]:
    """GPTQ of [experts, rows, columns] with one moment matrix per expert: the new FP32 weights and MLX's carrier."""
    kind, bits, group = fmt
    power = mx.diagonal(h, axis1=-2, axis2=-1)
    if correct:
        order, upper = factors(h)
    else:
        order = mx.broadcast_to(mx.arange(w.shape[2]), (w.shape[0], w.shape[2]))
        upper = mx.broadcast_to(mx.eye(w.shape[2]), (w.shape[0], w.shape[2], w.shape[2]))
    base, amax = mx.zeros((*w.shape[:2], w.shape[2] // group)), None
    if kind == "affine":
        _, scale, base = affine(w, bits, group, power)
    elif kind == "symmetric":
        _, scale = symmetric(w, bits, group, power)
    else:
        _, codes, amax = nvfp4(w, power, book=BOOKS[kind])
        scale = e4m3_value(codes.astype(mx.int16)) * (amax / NVFP4_DENOMINATOR)[:, None, None]
    top = mx.array(float(2 ** (bits - 1) - 1 if kind == "symmetric" else 2**bits - 1))
    pick = order[:, None, :]
    wide_scale = mx.take_along_axis(mx.repeat(mx.where(scale == 0, 1e-12, scale), group, axis=2), pick, 2)
    wide_base = mx.take_along_axis(mx.repeat(base, group, axis=2), pick, 2)
    rest, done = mx.take_along_axis(w, pick, 2), []
    for at in range(0, w.shape[2], BLOCK):
        end = at + BLOCK
        inner = upper[:, at:end, at:end]
        q, error = BLOCKS[kind](rest[..., :BLOCK], wide_scale[..., at:end], wide_base[..., at:end], inner, top)
        rest = rest[..., BLOCK:] - error @ upper[:, at:end, end:]
        done.append(q)
        mx.eval(rest, q)
    out = mx.take_along_axis(mx.concatenate(done, 2), mx.argsort(order, -1)[:, None, :], 2)
    mx.eval(out)
    return out, carrier(out, scale, base, None if amax is None else amax[:, None, None], kind, bits)


def activate(w13: mx.array, x: mx.array) -> mx.array:
    y = x @ w13.T
    gate, up = y[:, 0::2], y[:, 1::2]
    return mx.tanh(gate / 4.0) * 4.0 * mx.sigmoid(gate) * (mx.tanh(up / 25.0) * 25.0)


@dataclass(frozen=True)
class Plan:
    """How to requantize a layer's experts. A format of None keeps that matrix as it is."""

    w13: tuple[str, int, int] | None
    w2: tuple[str, int, int] | None
    correct: bool = True  # GPTQ; else each weight is rounded on its own
    ridge: float | None = None  # lets w2 absorb the error of w13, with this strength relative to its mean input power


def batch(own, layer: int, tokens: Tokens, prior13: mx.array, experts: range, plan: Plan):
    """New carriers for some experts, and [lost, total] output power on held-out tokens."""
    part, packed = slice(experts.start, experts.stop), {}
    inputs = [tokens.of(layer, e) for e in experts]
    w13, w2 = dequantized(own.w13, part), dequantized(own.w2, part)
    q13, q2 = w13, w2
    if plan.w13 is not None:
        h = mx.stack([shrunk(x * w, prior13) for x, w in inputs])
        q13, packed["w13"] = stacked(w13, plan.w13, h, plan.correct)
        del h
    if plan.w2 is not None:
        acts = [activate(q13[i], x) * w for i, (x, w) in enumerate(inputs)]
        power = sum(mx.square(a).sum() for a in acts) / max(1, sum(a.shape[0] for a in acts)) / w2.shape[2]
        # Hidden units of different experts have nothing in common, so the prior is only their average power.
        h, target = mx.stack([shrunk(a, power * mx.eye(w2.shape[2])) for a in acts]), w2
        if plan.ridge is not None:
            wanted = [(activate(w13[i], x) * w) @ w2[i].T for i, (x, w) in enumerate(inputs)]
            target = mx.stack([_ridge(a, y, w, plan.ridge) for a, y, w in zip(acts, wanted, w2, strict=True)])
        q2, packed["w2"] = stacked(target, plan.w2, h, plan.correct)
        del acts, h
    lost, total = mx.array(0.0), mx.array(0.0)
    for i, e in enumerate(experts):
        x, w = tokens.of(layer, e, held=True)
        y = (activate(w13[i], x) * w) @ w2[i].T
        lost = lost + mx.sum(mx.square((activate(q13[i], x) * w) @ q2[i].T - y))
        total = total + mx.sum(mx.square(y))
    mx.eval(packed, lost, total)
    mx.clear_cache()
    Pace.rest(0.4)
    return packed, np.array([lost.item(), total.item()])


def prior_of(tokens: Tokens, layer: int) -> mx.array:
    x = tokens.x[layer]
    x = x[:: max(1, x.shape[0] // 8000)].astype(mx.float32)
    prior = x.T @ x / x.shape[0]
    mx.eval(prior)
    return prior


def trial(model, layer: int, tokens: Tokens, plan: Plan, count: int = 32) -> float:
    """Relative output error on held-out tokens, from the first `count` experts."""
    own, prior = model.model.layers[layer].mlp.experts, prior_of(tokens, layer)
    Pace.last = time.time()
    parts = [batch(own, layer, tokens, prior, range(at, at + BATCH), plan)[1] for at in range(0, count, BATCH)]
    lost, total = sum(parts)
    return lost / total


def refit(model, layer: int, tokens: Tokens, plan: Plan) -> tuple[object, float]:
    """A new expert stack for one layer, and its relative output error on held-out tokens."""
    own, prior = model.model.layers[layer].mlp.experts, prior_of(tokens, layer)
    new = M.Inkling2Experts(model.args.text, _spec(own.w13, plan.w13), _spec(own.w2, plan.w2))
    kept: dict[str, list] = {"w13": [], "w2": []}
    error = np.zeros(2)
    Pace.last = time.time()
    for at in range(0, EXPERTS, BATCH):
        packed, lost = batch(own, layer, tokens, prior, range(at, at + BATCH), plan)
        error += lost
        for name, arrays in packed.items():
            kept[name].append(arrays)
    for name, fmt in (("w13", plan.w13), ("w2", plan.w2)):
        if fmt is None:
            setattr(new, name, getattr(own, name))
        else:
            _store(getattr(new, name), kept[name], fmt[0])
    return new, float(error[0] / error[1])


def _ridge(a: mx.array, y: mx.array, w2: mx.array, relative: float) -> mx.array:
    """The w2 nearest to the old one that best maps the new activations to the old outputs."""
    if a.shape[0] < 16:
        return w2
    h = a.T @ a
    strength = relative * mx.trace(h) / h.shape[0] + 1e-6
    miss = (y - a @ w2.T).T @ a
    low = mx.linalg.cholesky(h + strength * mx.eye(h.shape[0]), stream=mx.cpu)
    inner = mx.linalg.tri_inv(low, stream=mx.cpu)
    return w2 + (miss @ inner.T) @ inner


def _spec(proj, fmt) -> dict:
    if fmt is None:
        return {"mode": proj.mode, "bits": proj.bits, "group_size": proj.group_size}
    if fmt[0] in BOOKS:
        return {"mode": "nvfp4", "bits": 4, "group_size": 16}
    return {"mode": "affine", "bits": fmt[1], "group_size": fmt[2]}


def _store(proj, parts: list[tuple[mx.array, ...]], kind: str) -> None:
    codes, scales, extra = (mx.concatenate(p) for p in zip(*parts, strict=True))
    proj.weight, proj.scales = codes, scales
    if kind in BOOKS:
        proj.global_scale = extra.reshape(-1)
    else:
        proj.biases = extra
    mx.eval(proj.parameters())
