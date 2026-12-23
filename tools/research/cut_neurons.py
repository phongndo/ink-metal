"""How many neurons of the experts could stay unread if the gates were read first.

usage: cut_neurons.py [SECONDS]

An expert's output is w2 @ (act(gate) * up), so neuron j adds act_j * up_j * w2[:, j]. A rule scores each neuron, or
block of neurons, by its share of the energy that the token's eight experts add, and skips it under a threshold.
Every rule gets a curve: the share of neurons still read against the energy lost. `sum` scores with the true
contribution, which a program cannot know in time; `gate` replaces `up` by its RMS on calibration text.
Order and RMS come from calibration text, the curves from the evaluation prompts, in aligned windows of 8 tokens.
"""

import json
import sys
import time

import mlx.core as mx
import numpy as np
from cut_edit import NV3, Edit, calibration_items
from cut_lib import CORE_LAYERS, EXPERTS, HIDDEN, OUT, SCHEDULE, WINDOW, Hooks, Meter, Pace, dequantized, load_sets
from cut_refit import Tokens
from probe import load_target

UNITS = 1152
CUTS = 10.0 ** np.arange(-8.5, -1.4, 0.35)
CHECKED = (10, 12, 14, 16)  # the cuts whose real output error is measured, with all cross terms
LOSSES = (0.01, 0.001, 0.0003)
# Spread over the model, and first the ones that matter, in case the run hits its time limit.
LAYERS = (12, 2, 20, 6, 17, 9, 15, 0, 5, 18, 23)
PEAK = 30e9


class Windows:
    """MLP inputs and routes of whole windows of the continuations, by visit."""

    def __init__(self, model, items: dict, visits: set[int], every: int = 2) -> None:
        self.x: dict[int, mx.array] = {}
        self.experts: dict[int, np.ndarray] = {}
        self.weights: dict[int, np.ndarray] = {}
        meter, parts = Meter(model, items), {v: ([], [], []) for v in visits}
        for names in meter.batches:
            Pace.rest()
            length, rows = meter.width(names), []
            for i, name in enumerate(names):
                start, end = meter.span(name)
                start += -start % WINDOW
                for at in range(start, end - WINDOW + 1, WINDOW * every):
                    rows += range(i * length + at, i * length + at + WINDOW)
            picked = mx.array(rows)

            def tap(visit, kind, value, picked=picked):
                if kind == "mlp" and visit in parts:
                    parts[visit][0].append(value.reshape(-1, HIDDEN)[picked])
                    mx.eval(parts[visit][0][-1])

            def route(visit, experts, weights, picked=picked):
                if visit in parts:
                    parts[visit][1].append(np.array(experts[picked]))
                    parts[visit][2].append(np.array(weights[picked].astype(mx.float32)))
                return experts, weights

            Hooks.tap, Hooks.route = tap, route
            meter.hidden(names)
            mx.clear_cache()
        Hooks.clear()
        for visit, (x, experts, weights) in parts.items():
            self.x[visit] = mx.concatenate(x)
            mx.eval(self.x[visit])
            self.experts[visit], self.weights[visit] = np.concatenate(experts), np.concatenate(weights)


def gates(w13: mx.array, x: mx.array) -> tuple[mx.array, mx.array]:
    """act(gate) and the capped up, [rows, neurons] each."""
    y = x @ w13.T
    gate, up = y[:, 0::2], y[:, 1::2]
    return mx.tanh(gate / 4.0) * 4.0 * mx.sigmoid(gate), mx.tanh(up / 25.0) * 25.0


class Layer:
    """One layer's weights, and what calibration text says about its neurons."""

    def __init__(self, model, layer: int, tokens: Tokens) -> None:
        self.own = model.model.layers[layer].mlp.experts
        ups, uses, sizes = [], [], []
        for e in range(EXPERTS):
            w13, w2 = self.weights(e)
            sizes.append(mx.square(w2).sum(0))
            x, w = tokens.of(layer, e)
            if not x.shape[0]:
                ups.append(mx.ones(UNITS))
                uses.append(mx.zeros(UNITS))
                continue
            act, up = gates(w13, x)
            ups.append(mx.square(up).mean(0))
            uses.append(mx.square(act * up * w).mean(0) * sizes[-1])
            mx.eval(ups[-1], uses[-1], sizes[-1])
        self.up, self.use, self.size = mx.stack(ups), mx.stack(uses), mx.stack(sizes)
        self.order = mx.argsort(-self.use, -1)
        mx.eval(self.up, self.use, self.size, self.order)

    def weights(self, expert: int) -> tuple[mx.array, mx.array]:
        """FP32 weights of one expert. Never kept: a whole layer of them would take 4 GB."""
        part = slice(expert, expert + 1)
        return dequantized(self.own.w13, part)[0], dequantized(self.own.w2, part)[0]


@mx.compile
def _point(score: mx.array, energy: mx.array, cut: mx.array) -> mx.array:
    skip = score <= cut
    return mx.stack([1 - skip.mean(), mx.where(skip, energy, 0).sum()])


def blocks(a: mx.array, size: int, order: mx.array | None) -> mx.array:
    a = a if order is None else mx.take_along_axis(a, order, 1)
    return a.reshape(a.shape[0], -1, size).sum(-1)


def study(layer: Layer, x: mx.array, experts: np.ndarray, weights: np.ndarray) -> dict:
    """{rule: (share read per cut, share of the energy lost per cut)}, and the real errors for `CHECKED`."""
    rows, slots = np.nonzero(experts >= 0)
    by = np.argsort(experts[rows, slots], kind="stable")
    rows, slots = rows[by], slots[by]
    who = experts[rows, slots].astype(np.int64)
    ends, count = np.searchsorted(who, np.arange(EXPERTS + 1)), experts.shape[0]
    x, row, w = x.astype(mx.float32), mx.array(rows), mx.array(weights[rows, slots])[:, None]
    live, full, guess = [], [], []
    for e in range(EXPERTS):
        part = slice(int(ends[e]), int(ends[e + 1]))
        if part.stop > part.start:
            act, up = gates(layer.weights(e)[0], x[row[part]])
            live.append(act * up * w[part])
            full.append(mx.square(live[-1]) * layer.size[e])
            guess.append(mx.square(act * w[part]) * layer.up[e] * layer.size[e])
            mx.eval(live[-1], full[-1], guess[-1])
    live, full, guess = mx.concatenate(live), mx.concatenate(full), mx.concatenate(guess)

    def shares(a: mx.array) -> mx.array:
        total = mx.zeros(count).at[row].add(a.sum(-1))
        return a / total[row][:, None]

    full, guess = shares(full), shares(guess)
    mx.eval(full, guess)
    _, first, group = np.unique(rows // WINDOW * EXPERTS + who, return_index=True, return_inverse=True)
    reads, group, order = len(first), mx.array(group.reshape(-1)), layer.order[mx.array(who)]
    reader_order = layer.order[mx.array(who[first])]
    cuts, out = mx.array(CUTS.astype(np.float32)), {}

    def add(name: str, score: mx.array, energy: mx.array) -> None:
        mx.eval(score, energy)
        points = np.array([_point(score, energy, cut).tolist() for cut in cuts])
        out[name] = (points[:, 0], points[:, 1] / count)

    def widest(a: mx.array) -> mx.array:
        return mx.zeros((reads, a.shape[1])).at[group].maximum(a)

    def total(a: mx.array) -> mx.array:
        return mx.zeros((reads, a.shape[1])).at[group].add(a)

    together, checks = total(full), {}
    for source, score in (("sum", full), ("gate", guess)):
        add(f"{source}, per token", score, full)
        add(f"{source}, window", widest(score), together)
        for size in (16, 32):
            add(f"{source}, window, blocks of {size} by use", widest(blocks(score, size, order)),
                blocks(together, size, reader_order))  # fmt: skip
            add(f"{source}, window, blocks of {size} as stored", widest(blocks(score, size, None)),
                blocks(together, size, None))  # fmt: skip
        checks[source] = widest(blocks(score, 16, None))[group]
    use = layer.use / mx.maximum(layer.use.sum(-1, keepdims=True), 1e-30)
    add("static, neurons", use[mx.array(who[first])], together)

    # The literal question: neurons that hold 99%, 99.9% and 99.97% of one expert's own energy for one token.
    own = mx.sort(full, -1)
    own = mx.cumsum(own, -1) / mx.maximum(own.sum(-1, keepdims=True), 1e-30)
    out["needed"] = [float((own > loss).mean().item()) for loss in LOSSES]

    errors, wanted = {name: [mx.zeros((count, HIDDEN)) for _ in CHECKED] for name in checks}, mx.zeros((count, HIDDEN))
    for e in range(EXPERTS):
        part = slice(int(ends[e]), int(ends[e + 1]))
        if part.stop > part.start:
            w2 = layer.weights(e)[1]
            wanted = wanted.at[row[part]].add(live[part] @ w2.T)
            for name, score in checks.items():
                for i, cut in enumerate(CHECKED):
                    skipped = mx.repeat(score[part] <= float(CUTS[cut]), 16, axis=1)
                    lost = mx.where(skipped, live[part], 0) @ w2.T
                    errors[name][i] = errors[name][i].at[row[part]].add(lost)
            mx.eval(wanted, errors)
    size = mx.maximum(mx.square(wanted).sum(-1), 1e-30)
    out["error"] = {k: [float((mx.square(m).sum(-1) / size).mean().item()) for m in v] for k, v in errors.items()}
    return out


def output_error(layer: Layer, other, x: mx.array, experts: np.ndarray, weights: np.ndarray) -> float:
    """Mean relative error of the MLP output with other expert weights, on the same scale as `study`'s errors."""
    x, lost, wanted = x.astype(mx.float32), mx.zeros(x.shape), mx.zeros(x.shape)
    for e in range(EXPERTS):
        rows, slots = np.nonzero(experts == e)
        if len(rows):
            row, w = mx.array(rows), mx.array(weights[rows, slots])[:, None]
            w13, w2 = layer.weights(e)
            act, up = gates(w13, x[row])
            y = (act * up * w) @ w2.T
            act, up = gates(dequantized(other.w13, slice(e, e + 1))[0], x[row])
            z = (act * up * w) @ dequantized(other.w2, slice(e, e + 1))[0].T
            wanted, lost = wanted.at[row].add(y), lost.at[row].add(z - y)
            mx.eval(wanted, lost)
    return float((mx.square(lost).sum(-1) / mx.square(wanted).sum(-1)).mean().item())


def read_at(read: np.ndarray, lost: np.ndarray, loss: float) -> float:
    """Share of neurons read where the curve loses this much energy."""
    return float(np.interp(np.log10(loss), np.log10(np.maximum(lost, 1e-12)), read))


def part_of(visit: int) -> str:
    layer, p = SCHEDULE[visit]
    if layer in CORE_LAYERS:
        return f"pass {p + 1}"
    return "layers 0-5" if layer < CORE_LAYERS[0] else "layers 18-23"


def report(found: dict[int, dict]) -> None:
    names = [n for n in next(iter(found.values())) if n not in ("needed", "error")]
    parts = [p for p in ("layers 0-5", "pass 1", "pass 2", "pass 3", "layers 18-23") if p in map(part_of, found)]
    chosen = {p: [found[v] for v in found if part_of(v) == p] for p in parts} | {"all": list(found.values())}
    for part, visits in chosen.items():
        needed = np.mean([r["needed"] for r in visits], 0)
        print(f"{part} ({len(visits)} visits): share of neurons read at 1%, 0.1%, 0.03% of the energy lost")
        print("   " + f"{'needed by one token in one expert':46s}" + "  ".join(f"{s:.3f}" for s in needed))
        for name in names:
            read, lost = (np.mean([r[name][i] for r in visits], 0) for i in (0, 1))
            shares = [read_at(read, lost, loss) for loss in LOSSES]
            saved = [f"{100 * (1 - s) * 2 / 3:.0f}%" for s in shares]
            print(f"   {name:46s}" + "  ".join(f"{s:.3f}" for s in shares) + "   expert bytes saved " + " ".join(saved))
        for source in ("sum", "gate"):
            rule = f"{source}, window, blocks of 16 as stored"
            error = np.mean([r["error"][source] for r in visits], 0)
            read = np.mean([r[rule][0] for r in visits], 0)[list(CHECKED)]
            lost = np.mean([r[rule][1] for r in visits], 0)[list(CHECKED)]
            print(f"   real output error, {rule}: " + "  ".join(
                f"read {a:.3f} energy {b:.5f} error {c:.5f}" for a, b, c in zip(read, lost, error, strict=True)
            ))  # fmt: skip


def main() -> None:
    begin, limit = time.time(), float(sys.argv[1]) if len(sys.argv) > 1 else 190.0
    model = load_target()
    edit = Edit(model)
    items = calibration_items()
    tokens = Tokens(model, {n: items[n] for n in list(items)[::3]}, LAYERS)
    print(f"calibration: {tokens.x[LAYERS[0]].shape[0]} rows, {time.time() - begin:.0f}s", flush=True)
    visits = {v for v, (layer, _) in enumerate(SCHEDULE) if layer in LAYERS}
    windows = Windows(model, load_sets("bench/2", "eval/2"), visits)
    print(f"captured {next(iter(windows.x.values())).shape[0]} rows in windows, {time.time() - begin:.0f}s", flush=True)
    found, peers = {}, {}
    Pace.last = time.time()
    for i in LAYERS:
        layer = Layer(model, i, tokens)
        for visit, (at, _) in enumerate(SCHEDULE):
            if at == i:
                found[visit] = study(layer, windows.x[visit], windows.experts[visit], windows.weights[visit])
                mx.clear_cache()
                Pace.rest(0.4)
        if i in (6, 12, 17):
            other = edit.requantized(i, NV3)
            visit = i + 12
            peers[i] = output_error(layer, other, windows.x[visit], windows.experts[visit], windows.weights[visit])
            print(f"layer {i}: plain nvfp3 has an output error of {peers[i]:.5f} in pass 2", flush=True)
            del other
        tokens.x.pop(i)
        del layer
        mx.clear_cache()
        print(f"layer {i} done, {time.time() - begin:.0f}s, {mx.get_peak_memory() / 1e9:.1f} GB", flush=True)
        if time.time() - begin > limit or mx.get_peak_memory() > PEAK:
            print("stopped early", flush=True)
            break
    report(found)
    saved = {
        str(v): {k: [np.asarray(c).tolist() for c in r[k]] if k != "error" else r[k] for k in r}
        for v, r in found.items()
    }
    (OUT / "neurons.json").write_text(json.dumps({"cuts": CUTS.tolist(), "nvfp3": peers, "visits": saved}))


if __name__ == "__main__":
    main()
