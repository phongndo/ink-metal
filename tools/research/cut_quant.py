"""Quantizers with a weighted least-squares search, for whole matrices held as [..., rows, columns].

`power` is the mean square of each input column on calibration text; errors are weighted by it, because the output
error of a row is sum_j power_j * (w_j - w'_j)^2 when inputs are uncorrelated.

Formats, with their bits per weight: affine (a scale and an offset in BF16 per group), symmetric (a scale in BF16 per
group), nvfp4 (E2M1 codes, an E4M3 scale per 16, one FP32 scale per matrix).
"""

from functools import partial

import mlx.core as mx

E2M1 = mx.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
NVFP4_DENOMINATOR = 2688.0


def bits_per_weight(kind: str, bits: int, group: int) -> float:
    if kind.startswith("nvfp"):
        return bits + 0.5
    return bits + (32 if kind == "affine" else 16) / (group or 2304)


def _grouped(w: mx.array, power: mx.array | None, group: int) -> tuple[mx.array, mx.array]:
    g = w.astype(mx.float32).reshape(*w.shape[:-1], -1, group)
    if power is None:
        return g, mx.ones((1, group))
    # `power` is [columns], or [experts, columns] for stacked weights. A floor keeps weights of silent inputs from
    # growing without bound.
    p = power.astype(mx.float32)
    p = p / mx.maximum(p.mean(-1, keepdims=True), 1e-30) + 1e-3
    return g, p.reshape(*((p.shape[0], 1) if p.ndim > 1 else ()), -1, group)


@partial(mx.compile, shapeless=False)
def _affine_step(g, p, low, scale, top):
    """Codes for (low, scale), then the best scale and offset for those codes, and the weighted error."""
    q = mx.clip(mx.round((g - low) / scale), 0, top)
    sp, sq, sw = mx.sum(p, -1, keepdims=True), mx.sum(p * q, -1, keepdims=True), mx.sum(p * g, -1, keepdims=True)
    sqq, sqw = mx.sum(p * q * q, -1, keepdims=True), mx.sum(p * q * g, -1, keepdims=True)
    det = sp * sqq - sq * sq
    fit = mx.where(det > 1e-12 * sp * sqq, (sp * sqw - sq * sw) / mx.maximum(det, 1e-30), scale)
    fit = fit.astype(mx.bfloat16).astype(mx.float32)
    base = ((sw - fit * sq) / sp).astype(mx.bfloat16).astype(mx.float32)
    return base, fit, mx.sum(p * mx.square(g - base - fit * q), -1, keepdims=True)


def affine(w: mx.array, bits: int, group: int, power: mx.array | None = None, steps: int = 7):
    """(codes, scales, offsets) with w ~ codes * scale + offset."""
    g, p = _grouped(w, power, group)
    top = mx.array(float(2**bits - 1))
    low, high = g.min(-1, keepdims=True), g.max(-1, keepdims=True)
    middle, span = (low + high) / 2, mx.maximum(high - low, 1e-12)
    best = None
    for i in range(steps):
        width = span * (1 - i * (0.5 / steps if bits < 4 else 0.3 / steps))
        tried = _affine_step(g, p, middle - width / 2, width / top, top)
        tried = min_error(tried, _affine_step(g, p, tried[0], mx.where(tried[1] == 0, 1e-12, tried[1]), top))
        best = tried if best is None else min_error(best, tried)
        mx.eval(best)
    assert best is not None
    base, scale, _ = best
    codes = mx.clip(mx.round((g - base) / mx.where(scale == 0, 1e-12, scale)), 0, top)
    return codes.astype(mx.uint8).reshape(w.shape), scale[..., 0], base[..., 0]


@mx.compile
def min_error(a, b):
    keep = a[2] <= b[2]
    return tuple(mx.where(keep, x, y) for x, y in zip(a, b, strict=True))


@mx.compile
def _symmetric_step(g, p, scale, top):
    q = mx.clip(mx.round(g / scale), -top - 1, top)
    fit = mx.sum(p * q * g, -1, keepdims=True) / mx.maximum(mx.sum(p * q * q, -1, keepdims=True), 1e-30)
    fit = fit.astype(mx.bfloat16).astype(mx.float32)
    return fit, fit, mx.sum(p * mx.square(g - fit * q), -1, keepdims=True)


def symmetric(w: mx.array, bits: int, group: int, power: mx.array | None = None, steps: int = 8):
    """(signed codes, scales). The scale may be negative, so that the extra code -2^(b-1) serves either sign."""
    g, p = _grouped(w, power, group)
    top = mx.array(float(2 ** (bits - 1) - 1))
    peak = mx.take_along_axis(g, mx.argmax(mx.abs(g), -1, keepdims=True), -1)
    peak = mx.where(mx.abs(peak) < 1e-12, 1e-12, peak)
    best = None
    for i in range(steps):
        tried = _symmetric_step(g, p, -peak * (1 - i * 0.5 / steps) / (top + 1), top)
        again = _symmetric_step(g, p, mx.where(tried[0] == 0, 1e-12, tried[0]), top)
        tried = min_error(tried, again)
        best = tried if best is None else min_error(best, tried)
        mx.eval(best)
    assert best is not None
    scale = best[0]
    codes = mx.clip(mx.round(g / mx.where(scale == 0, 1e-12, scale)), -top - 1, top)
    return codes.astype(mx.int8).reshape(w.shape), scale[..., 0]


def e4m3(v: mx.array) -> mx.array:
    """Nearest positive E4M3 value."""
    v = mx.clip(v, 2.0**-9, 448.0)
    step = mx.power(2.0, mx.maximum(mx.floor(mx.log2(v)), -6.0) - 3.0)
    return mx.clip(mx.round(v / step) * step, 2.0**-9, 448.0)


def e4m3_bits(v: mx.array) -> mx.array:
    e = mx.floor(mx.log2(v) + 1e-6)
    normal = (e + 7) * 8 + mx.round((v / mx.power(2.0, e) - 1) * 8)
    return mx.where(v < 2.0**-6, mx.round(v * 512.0), normal).astype(mx.uint8)


class Book:
    """Magnitudes a code can stand for, a subset of E2M1's. `nibble` holds their E2M1 codes."""

    def __init__(self, *picks: int) -> None:
        self.nibble = mx.array(picks, mx.uint8)
        self.levels = E2M1[self.nibble]
        self.edges = (self.levels[1:] + self.levels[:-1]) / 2
        mx.eval(self.nibble, self.levels, self.edges)  # compiled functions cannot capture open graphs

    def index(self, a: mx.array) -> mx.array:
        """Nearest magnitude of |w| / scale."""
        return sum((a > edge).astype(mx.uint8) for edge in self.edges)


FP4 = Book(*range(8))
# 0.5, 1.5, 3 and 6 with a sign: 3 bits. The best four of E2M1's eight for Gaussian weights in blocks of 16.
FP3 = Book(1, 3, 5, 7)


def _block_error(g, p, scale, book: Book):
    q = book.levels[book.index(mx.abs(g) / scale)] * scale
    return scale, scale, mx.sum(p * mx.square(mx.abs(g) - q), -1, keepdims=True)


BOOKS = {"nvfp4": FP4, "nvfp3": FP3}
ERRORS = {book: mx.compile(partial(_block_error, book=book)) for book in (FP4, FP3)}


def nvfp4(w: mx.array, power: mx.array | None = None, steps: int = 9, book: Book = FP4):
    """(packed codes, E4M3 scale bytes, tensor amax) of [experts, rows, columns], in MLX's carrier. With the book FP3
    the codes need only 3 bits; the carrier still spends 4."""
    g, p = _grouped(w, power, 16)
    amax = mx.abs(w).max(axis=(-2, -1)).astype(mx.float32)
    unit = (amax / NVFP4_DENOMINATOR)[:, None, None, None]
    peak = mx.maximum(mx.abs(g).max(-1, keepdims=True), 1e-12) / 6.0
    best = None
    for i in range(steps):
        tried = ERRORS[book](g, p, e4m3(peak * (1.25 - i * 0.65 / (steps - 1)) / unit) * unit)
        best = tried if best is None else min_error(best, tried)
        mx.eval(best)
    assert best is not None
    scale = best[0]
    q = book.nibble[book.index(mx.abs(g) / scale)] + 8 * (g < 0).astype(mx.uint8)
    return pack(q.reshape(w.shape), 4), e4m3_bits((scale / unit)[..., 0]), amax


def e4m3_value(b: mx.array) -> mx.array:
    e, m = (b >> 3).astype(mx.float32), (b & 7).astype(mx.float32)
    return mx.where(e > 0, mx.power(2.0, e - 7) * (1 + m / 8), m / 512.0)


def narrow(weight: mx.array, scales: mx.array) -> tuple[mx.array, mx.array]:
    """NVFP4 whose block scales fit 4 bits: the row's largest scale code minus 0 to 15.

    A block whose scale is smaller still (its weights are tiny next to the row's) takes the smallest allowed scale, and
    its codes are rounded again.
    """
    wide = scales.astype(mx.int16)
    held = mx.maximum(wide, wide.max(-1, keepdims=True) - 15)
    ratio = (e4m3_value(wide) / e4m3_value(held))[..., None]
    nibbles = mx.stack([(weight >> (4 * i)) & 15 for i in range(8)], -1).astype(mx.uint8)
    codes = nibbles.reshape(*scales.shape, 16)
    a = E2M1[codes & 7] * ratio
    q = FP4.index(a)
    q = mx.where((held > wide)[..., None], q | (codes & 8), codes)
    return pack(q.reshape(*scales.shape[:-1], -1), 4), held.astype(mx.uint8)


def pack(codes: mx.array, bits: int) -> mx.array:
    """MLX's layout: codes from the low bits of consecutive uint32 words."""
    from probe import M

    if bits == 8:
        return codes.astype(mx.uint8).view(mx.uint32)
    return M.sanitize_weights.__globals__["_pack_codes"](codes, bits)


def fake(w: mx.array, kind: str, bits: int, group: int, power: mx.array | None = None, search: bool = True) -> mx.array:
    """The FP32 matrix that the quantized one stands for. Works in row chunks. Group 0 is one scale for the row."""
    group = group or w.shape[1]
    parts = []
    for at in range(0, w.shape[0], 8192):
        rows = w[at : at + 8192]
        if kind == "affine":
            codes, scale, base = affine(rows, bits, group, power, 7 if search else 1)
            q = codes.reshape(*rows.shape[:-1], -1, group).astype(mx.float32)
            part = (q * scale[..., None] + base[..., None]).reshape(rows.shape)
        elif kind == "symmetric":
            codes, scale = symmetric(rows, bits, group, power, 8 if search else 1)
            q = codes.reshape(*rows.shape[:-1], -1, group).astype(mx.float32)
            part = (q * scale[..., None]).reshape(rows.shape)
        else:
            packed, scales, amax = nvfp4(rows[None], power, book=BOOKS[kind])
            part = mx.dequantize(packed, scales, group_size=16, bits=4, mode="nvfp4", dtype=mx.float32)[0]
            part = part * (amax[0] / NVFP4_DENOMINATOR)
        mx.eval(part)
        parts.append(part)
    return parts[0] if len(parts) == 1 else mx.concatenate(parts)
