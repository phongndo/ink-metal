"""Calibration statistics: input powers for the quantizers, and how much each expert, unit and route contributes.

Run by cut_ref.py stats. Needs tokens-calibration.json in $CUT_DIR and writes stats.npz there.
"""

import mlx.core as mx
import numpy as np
from cut_edit import calibration_items
from cut_lib import CORE_LAYERS, EXPERTS, HIDDEN, LAYERS, OUT, SCHEDULE, Hooks, Meter, dequantized
from probe import M

UNITS = 1152
LAST_VISIT = [max(v for v, (i, _) in enumerate(SCHEDULE) if i == layer) for layer in range(LAYERS)]


class Tally:
    """Sums over calibration tokens, all as lazy arrays evaluated once per batch."""

    def __init__(self) -> None:
        self.power: dict[str, mx.array] = {}
        self.count: dict[str, int] = {}
        self.act = [mx.zeros((EXPERTS, UNITS)) for _ in range(LAYERS)]  # activation power, for w2's columns
        self.unit = [mx.zeros((EXPERTS, UNITS)) for _ in range(LAYERS)]  # the same times the squared route weight
        self.uses = [mx.zeros((EXPERTS,)) for _ in range(LAYERS)]
        self.inputs: dict[int, list[mx.array]] = {}
        self.mask = mx.array(True)
        self.weights = mx.array(0.0)

    def tap(self, visit: int, kind: str, x: mx.array) -> None:
        flat = x.reshape(-1, x.shape[-1]).astype(mx.float32) * self.mask
        key = f"{kind}{visit}"
        self.power[key] = self.power.get(key, mx.zeros((flat.shape[-1],))) + mx.square(flat).sum(0)
        self.count[key] = self.count.get(key, 0) + int(self.mask.sum().item())
        if kind == "mlp" and visit in LAST_VISIT:
            self.inputs.setdefault(visit, []).append(flat.astype(mx.bfloat16))

    def step(self) -> None:
        mx.eval(self.power, self.act, self.unit, self.uses, self.inputs)


def watch(tally: Tally) -> None:
    """Routes experts in expert order and records the unit activations on the way."""

    def routes(self, x, inds, call=None, sorted_rows=False):
        layer = SCHEDULE[Hooks.visit][0]
        x_tok, row_map, idx, inv = M.sort_routes(mx.expand_dims(x, (-2, -3)), inds)
        y = self.w13(x_tok[row_map], idx, True, (x_tok, row_map))
        s13 = self.w13.post_scale(idx, x.dtype)
        s13 = None if s13 is None else s13[..., None, None].astype(y.dtype)
        act = M._softcapped_swiglu(y[..., 0::2], y[..., 1::2], self._gcap, self._ucap, s13)
        live = (tally.weights * tally.mask).reshape(-1)[mx.argsort(inv)]
        power = mx.square(act.reshape(-1, UNITS).astype(mx.float32)) * (live > 0)[:, None]
        flat = idx.reshape(-1)
        tally.act[layer] = tally.act[layer].at[flat].add(power)
        tally.unit[layer] = tally.unit[layer].at[flat].add(power * mx.square(live)[:, None])
        tally.uses[layer] = tally.uses[layer].at[flat].add(live > 0)
        z = M._scatter_unsort(self.w2(act, idx, True), inv, inds.shape).squeeze(-2)
        return (z, None) if sorted_rows else z

    def route(_visit, experts, weights):
        tally.weights = weights
        return experts, weights

    M.Inkling2Experts.routes = routes
    Hooks.route, Hooks.tap = route, tally.tap


def low_share(c: np.ndarray, cuts=(0.125, 0.25, 0.5)) -> np.ndarray:
    """Share of a row's total held by its smallest `cut` of entries, averaged over rows."""
    s = np.sort(c, -1).cumsum(-1) / np.maximum(c.sum(-1, keepdims=True), 1e-30)
    return np.array([s[..., int(cut * c.shape[-1]) - 1].mean() for cut in cuts])


def expert_report(model, tally: Tally) -> None:
    print("share of the output power held by the weakest 1/8, 1/4, 1/2 of: units | input blocks of 16 | output blocks")
    for layer in range(LAYERS):
        experts, units, blocks, outs = model.model.layers[layer].mlp.experts, [], [], []
        x_power = tally.power[f"mlp{LAST_VISIT[layer]}"]
        act = tally.act[layer] / mx.maximum(tally.uses[layer], 1)[:, None]
        for at in range(0, EXPERTS, 16):
            part = slice(at, at + 16)
            w13, w2 = mx.square(dequantized(experts.w13, part)), mx.square(dequantized(experts.w2, part))
            units.append(tally.unit[layer][part] * w2.sum(1))
            blocks.append((w13.sum(1) * x_power).reshape(16, -1, 16).sum(-1))
            outs.append((w2 @ act[part][..., None])[..., 0].reshape(16, -1, 16).sum(-1))
            mx.eval(units[-1], blocks[-1], outs[-1])
        used = np.array(tally.uses[layer]) >= 16
        shares = [low_share(np.array(mx.concatenate(p))[used]).round(4).tolist() for p in (units, blocks, outs)]
        print(f"  layer {layer:2d} ({used.sum()} experts)", *shares, flush=True)


def twins(model, tally: Tally) -> None:
    """For each expert, the relative error of answering its tokens with the best other expert (optimally scaled)."""
    print(
        "redirecting an expert to its best substitute, relative squared error (1 = as bad as dropping): min, 10%, 50%"
    )
    rng = np.random.default_rng(0)
    for layer in range(LAYERS):
        x = mx.concatenate(tally.inputs[LAST_VISIT[layer]])
        x = x[mx.array(rng.permutation(np.flatnonzero(np.array(mx.abs(x).sum(-1) > 0)))[:512])]
        moe = model.model.layers[layer].mlp
        inds, _ = ORIGINAL_ROUTE(moe, x)
        every = mx.broadcast_to(mx.arange(EXPERTS, dtype=mx.uint32), (x.shape[0], EXPERTS))
        z = ORIGINAL_ROUTES(moe.experts, x, every).astype(mx.float32)
        scale = moe.experts.w2.post_scale(every, mx.bfloat16)
        z = z if scale is None else z * scale[..., None]
        hit = mx.zeros((x.shape[0], EXPERTS)).at[mx.arange(x.shape[0])[:, None], inds].add(1.0)
        # dots[e, f] = sum over e's tokens of <z_e, z_f>; norms[e, f] = sum over e's tokens of |z_f|^2
        dots = mx.sum((z @ z.transpose(0, 2, 1)) * hit[..., None], 0)
        norms = hit.T @ mx.square(z).sum(-1)
        error = 1 - mx.square(dots) / mx.maximum(norms * mx.diagonal(norms)[:, None], 1e-20)
        error = np.array(mx.where(mx.eye(EXPERTS) > 0, 9.0, error)).min(1)[np.array(hit.sum(0)) >= 8]
        print(f"  layer {layer:2d}", np.percentile(error, [0, 10, 50]).round(3).tolist(), flush=True)
        mx.clear_cache()


def scale_report(model) -> None:
    """Could the NVFP4 block scales (one byte per 16 weights) be stored in 4 bits?"""
    print(
        "NVFP4 block scales: range of codes in a row, 50%, 99%, max; rows that fit 16 consecutive codes; code entropy"
    )
    for layer in (0, 6, 12, 17, 19):
        experts = model.model.layers[layer].mlp.experts
        for name, proj in (("w13", experts.w13), ("w2", experts.w2)):
            s = np.array(proj.scales).astype(int)
            spread = (s.max(-1) - s.min(-1)).ravel()
            codes = np.unpackbits(np.array(proj.weight[:8]).view(np.uint8)[..., None], axis=-1, bitorder="little")
            nibbles = codes.reshape(-1, 4) @ np.array([1, 2, 4, 8])
            p = np.bincount(nibbles, minlength=16) / nibbles.size
            entropy = -(p[p > 0] * np.log2(p[p > 0])).sum()
            fits = (spread < 16).mean()
            print(f"  layer {layer} {name}", np.percentile(spread, [50, 99, 100]), f"{fits:.4f} {entropy:.2f} bits")


ORIGINAL_ROUTE, ORIGINAL_ROUTES = M.Inkling2MoE.route, M.Inkling2Experts.routes


def collect(model) -> None:
    items = calibration_items()
    tally = Tally()
    watch(tally)
    meter, ranks, final = Meter(model, items), [], mx.zeros((HIDDEN,))
    for names in meter.batches:
        length = meter.width(names)
        live = np.array([[t < len(items[n]["ids"]) for t in range(length)] for n in names]).reshape(-1, 1)
        tally.mask = mx.array(live)
        h, routes, _ = meter.hidden(names)
        final = final + mx.sum(mx.square(h.reshape(-1, HIDDEN).astype(mx.float32)) * tally.mask, 0)
        tally.step()
        ranks.append(np.stack([-np.sort(-np.array(w), -1) for _, w in routes])[:, live[:, 0]] / 8)
        mx.clear_cache()
    M.Inkling2Experts.routes = ORIGINAL_ROUTES
    Hooks.clear()
    tokens = sum(r.shape[1] for r in ranks)
    weights = np.concatenate(ranks, 1)
    print("calibration tokens", tokens, "peak", round(mx.get_peak_memory() / 1e9, 1), "GB")
    print("normalised route weight by rank, mean:", weights.mean((0, 1)).round(4).tolist())
    for cut in (0.01, 0.02, 0.03, 0.05, 0.08):
        by_pass = [weights[[v for v, s in enumerate(SCHEDULE) if key(s)]] for key in GROUPS.values()]
        print(
            f"routes under {cut}:", dict(zip(GROUPS, [round(float((w < cut).mean()), 4) for w in by_pass], strict=True))
        )
    arrays = {f"power/{k}": np.array(v / tally.count[k]) for k, v in tally.power.items()}
    arrays["power/head"] = np.array(final / tokens)
    arrays["uses"] = np.stack([np.array(u) for u in tally.uses])
    for name, rows in (("act", tally.act), ("unit", tally.unit)):
        full = np.stack([np.array(r / mx.maximum(u, 1)[:, None]) for r, u in zip(rows, tally.uses, strict=True)])
        arrays[name] = full.astype(np.float16) if full.max() < 6e4 else full
    np.savez_compressed(OUT / "stats.npz", allow_pickle=False, **arrays)
    print(
        "experts with under 0.1% of a layer's routes:", (arrays["uses"] < 1e-3 * arrays["uses"].sum(1)[:, None]).sum(1)
    )
    scale_report(model)
    expert_report(model, tally)
    twins(model, tally)


GROUPS = {
    "prelude": lambda s: s[0] < 6,
    "pass 1": lambda s: s[0] in CORE_LAYERS and s[1] == 0,
    "pass 2": lambda s: s[1] == 1,
    "pass 3": lambda s: s[1] == 2,
    "coda": lambda s: s[0] >= 18,
}
