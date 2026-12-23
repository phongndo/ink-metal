"""Quantization that corrects itself: after each column is rounded, the columns still open absorb its output error
(GPTQ). It needs the second moments of each layer's inputs, gathered here from calibration text and kept in RAM.
"""

from collections.abc import Iterable

import mlx.core as mx
import numpy as np
from cut_lib import SCHEDULE, Hooks, Meter
from cut_quant import (
    BOOKS,
    NVFP4_DENOMINATOR,
    affine,
    e4m3_bits,
    e4m3_value,
    nvfp4,
    pack,
    symmetric,
)

BLOCK, DAMP = 128, 0.01
Moments = dict[tuple[str, int], mx.array]


def moments(model, items: dict, kinds: Iterable[str]) -> Moments:
    """X^T X of the inputs named by `kinds` (q, k, v, o, mlp), by layer, over all passes."""
    out: Moments = {}
    wanted, meter = set(kinds), Meter(model, items)
    for names in meter.batches:
        length = meter.width(names)
        live = np.array([[t < len(items[n]["ids"]) for t in range(length)] for n in names]).reshape(-1)
        rows = mx.array(np.flatnonzero(live))

        def tap(visit, kind, x, rows=rows):
            if kind in wanted:
                key = (kind, SCHEDULE[visit][0])
                flat = x.reshape(-1, x.shape[-1])[rows].astype(mx.float32)
                out[key] = out.get(key, mx.zeros((flat.shape[1],) * 2)) + flat.T @ flat
                mx.eval(out[key])

        Hooks.tap = tap
        meter.hidden(names)
        mx.clear_cache()
    Hooks.clear()
    return out


def factor(h: mx.array) -> tuple[mx.array, mx.array]:
    """Column order (most active input first) and the upper Cholesky factor of the damped inverse in that order."""
    power = mx.diagonal(h)
    order = mx.argsort(-power)
    h = h[order][:, order] / power.mean()
    h = h + DAMP * mx.eye(h.shape[0])
    # With J the reversal and J H J = L L^T, the factor of H^-1 is J L^-1 J.
    low = mx.linalg.cholesky(h[::-1, ::-1], stream=mx.cpu)
    upper = mx.linalg.tri_inv(low, stream=mx.cpu)[::-1, ::-1]
    mx.eval(order, upper)
    return order, upper


def nearest(w, scale, base, top, kind: str):
    if kind in BOOKS:
        level = BOOKS[kind].levels[BOOKS[kind].index(mx.abs(w) / scale)]
        return mx.where(w < 0, -level, level) * scale
    low = -top - 1 if kind == "symmetric" else mx.zeros_like(top)
    return mx.clip(mx.round((w - base) / scale), low, top) * scale + base


def _make_block(kind: str):
    def run(w, scale, base, upper, top):
        kept, errors = [], []
        # `w` is [rows, columns] with one `upper`, or [experts, rows, columns] with one each.
        for i in range(w.shape[-1]):
            column = w[..., 0]
            q = nearest(column, scale[..., i], base[..., i], top, kind)
            error = (column - q) / upper[..., i, i][..., None]
            kept.append(q)
            errors.append(error)
            w = w[..., 1:] - error[..., None] * upper[..., None, i, i + 1 :]
        return mx.stack(kept, -1), mx.stack(errors, -1)

    return mx.compile(run)


BLOCKS = {kind: _make_block(kind) for kind in ("affine", "symmetric", *BOOKS)}


def corrected(w: mx.array, kind: str, bits: int, group: int, h: mx.array, prepared=None):
    """(FP32 matrix the quantized one stands for, scales, offsets, amax) of [rows, columns] `w`. Scales are fixed first,
    by the search in cut_quant; only the rounding of the weights depends on the other columns."""
    order, upper = prepared or factor(h)
    w = w.astype(mx.float32)
    power, columns = mx.diagonal(h), w.shape[1]
    group = group or columns
    base, amax = mx.zeros((w.shape[0], columns // group)), mx.array([1.0])
    if kind == "affine":
        _, scale, base = affine(w, bits, group, power)
    elif kind == "symmetric":
        _, scale = symmetric(w, bits, group, power)
    else:
        _, bytes_, amax = nvfp4(w[None], power, book=BOOKS[kind])
        scale = e4m3_value(bytes_[0].astype(mx.int16)) * (amax[0] / NVFP4_DENOMINATOR)
    top = mx.array(float(2 ** (bits - 1) - 1 if kind == "symmetric" else 2**bits - 1))
    wide_scale = mx.repeat(mx.where(scale == 0, 1e-12, scale), group, axis=1)[:, order]
    wide_base = mx.repeat(base, group, axis=1)[:, order]
    rest, done = w[:, order], []
    for at in range(0, columns, BLOCK):
        end = at + BLOCK
        q, error = BLOCKS[kind](
            rest[:, :BLOCK], wide_scale[:, at:end], wide_base[:, at:end], upper[at:end, at:end], top
        )
        rest = rest[:, BLOCK:] - error @ upper[at:end, end:]
        done.append(q)
        mx.eval(rest, q)
    out = mx.concatenate(done, 1)[:, mx.argsort(order)]
    mx.eval(out)
    return out, scale, base, amax


def carrier(q: mx.array, scale: mx.array, base: mx.array, amax, kind: str, bits: int) -> tuple[mx.array, ...]:
    """(packed codes, scales, offsets or tensor amax) of a matrix that already lies on its grid, for MLX's kernels."""
    groups = q.reshape(*scale.shape, -1)
    live = mx.where(scale == 0, 1e-12, scale)[..., None]
    if kind in BOOKS:
        codes = BOOKS[kind].nibble[BOOKS[kind].index(mx.abs(groups) / live)] + 8 * (groups < 0).astype(mx.uint8)
        return pack(codes.reshape(q.shape), 4), e4m3_bits(scale * (NVFP4_DENOMINATOR / amax)), amax
    shift = 2 ** (bits - 1) if kind == "symmetric" else 0
    codes = mx.round((groups - base[..., None]) / live) + shift
    packed = pack(codes.astype(mx.uint8).reshape(q.shape), bits)
    return packed, scale.astype(mx.bfloat16), (base - shift * scale).astype(mx.bfloat16)


def output_error(w: mx.array, q: mx.array, h: mx.array) -> float:
    """Mean squared output error relative to the output, on the calibration inputs."""
    d, w = w.astype(mx.float32) - q, w.astype(mx.float32)
    return (mx.sum((d @ h) * d) / mx.sum((w @ h) * w)).item()
