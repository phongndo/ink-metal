"""Target forward over a token stream plus tree rows hanging off it, all in one pass.

Rows [0, T) are the stream. Then G groups of M rows follow; each row names its parent row, in the stream or in its
own group. The convolutions read ancestors instead of neighbours, and attention sees ancestors only.
"""

import mlx.core as mx
import numpy as np
from omlx.patches.inkling2 import kernels
from omlx.patches.inkling2 import model as M
from probe import CORE, CORE_END, visit

EXITS = (12, 18, 24, 30, 36, 42)


class Tree:
    def __init__(self, stream: int, parents: np.ndarray):
        """`parents` [G, M]: absolute parent row of each extra row, always earlier than the row itself."""
        groups, size = parents.shape
        total = stream + groups * size
        parent = np.concatenate([np.arange(-1, stream - 1), parents.reshape(-1)])
        depth = np.concatenate([np.arange(stream), np.zeros(groups * size, int)])
        sees = np.zeros((groups * size, size), bool)
        last = np.zeros(groups * size, int)
        for row in range(stream, total):
            at, up = row - stream, parent[row]
            depth[row] = depth[up] + 1
            if up >= stream:
                sees[at] = sees[up - stream]
                last[at] = last[up - stream]
            else:
                last[at] = up
            sees[at, at % size] = True
        lags = [np.arange(total)]
        for _ in range(3):
            lags.append(np.where(lags[-1] >= 0, parent[lags[-1]], -1))
        self.lags = [mx.array(lag + 1) for lag in lags]
        self.stream, self.groups, self.size, self.depth = stream, groups, size, depth
        own = depth[stream:].reshape(groups, size)
        distance = np.concatenate(
            [own[:, :, None] - np.arange(stream), own[:, :, None] - own[:, None, :]], axis=2
        )  # [G, M, T + M]
        visible = np.concatenate(
            [np.arange(stream) <= last.reshape(groups, size, 1), sees.reshape(groups, size, size)], axis=2
        )
        assert distance[visible].max() < 1024
        self.distance, self.visible = mx.array(np.clip(distance, 0, 1023)), mx.array(visible)
        self.saved = {
            name: getattr(kernels, name)
            for name in ("short_conv", "moe_short_conv", "dynamic_conv", "banded_sink_attention")
        }

    def __enter__(self):
        for name in self.saved:
            setattr(kernels, name, getattr(self, name))
        return self

    def __exit__(self, *_):
        for name, original in self.saved.items():
            setattr(kernels, name, original)

    def padded(self, x: mx.array) -> mx.array:
        return mx.concatenate([mx.zeros((1, x.shape[-1])), x[0].astype(mx.float32)])

    def short_conv(self, x, w, state, scale, residual=None, out_dtype=None, dtype=None):
        x = x.astype(dtype or x.dtype)
        xp = self.padded(x)
        out = w[:, 0] * xp[self.lags[3]]
        for lag in (2, 1, 0):
            out = out + w[:, 3 - lag] * xp[self.lags[lag]]
        out = ((out.astype(w.dtype).astype(mx.float32) + xp[1:]) * scale).astype(x.dtype)[None]
        if residual is not None:
            out = residual.astype(mx.float32) + out.astype(mx.float32)
        return out.astype(out_dtype or x.dtype), state

    def moe_short_conv(self, *_):
        return None

    def dynamic_conv(self, x, dyn, static_w, state, heads, scale, out_dtype=None):
        xp, (_, rows, c) = self.padded(x), x.shape
        dyn = dyn[0].astype(mx.float32).reshape(rows, heads, 1, 4)
        out = mx.zeros((rows, heads, c // heads))
        for lag in range(4):
            tap = static_w[lag].reshape(heads, c // heads) + dyn[..., lag]
            out = out + xp[self.lags[lag]].reshape(rows, heads, c // heads) * tap
        out = (out.reshape(rows, c) + xp[1:]) * scale
        return out.astype(x.dtype).astype(out_dtype or x.dtype)[None], state

    def banded_sink_attention(self, q, k, v, rel, sink, *, scale, window=0, left_padding=None, tails=None):
        t, g, m = self.stream, self.groups, self.size
        main = self.saved["banded_sink_attention"](
            q[:, :, :t], k[:, :, :t], v[:, :, :t], rel[:, :t], sink[:, :t], scale=scale, window=window
        )

        def grouped(x):  # [1, heads, G * M, D] -> [G, heads, M, D]
            return x[0, :, t:].reshape(x.shape[1], g, m, -1).transpose(1, 0, 2, 3)

        def keys(x):
            shared = mx.concatenate([mx.zeros_like(x[:, :, :1]), x[:, :, :t]], axis=2)
            return mx.concatenate([mx.broadcast_to(shared, (g, *shared.shape[1:])), grouped(x)], axis=2)

        heads = q.shape[1]
        band = rel[0, t:].reshape(g, m, heads, -1).transpose(0, 2, 1, 3)
        at = mx.broadcast_to(self.distance[:, None], (g, heads, m, t + m))
        bias = mx.where(self.visible[:, None], mx.take_along_axis(band, at, axis=-1), -mx.inf)
        first = sink[0, t:].reshape(g, m, heads, 1).transpose(0, 2, 1, 3)
        mask = mx.concatenate([first.astype(q.dtype), bias.astype(q.dtype)], axis=-1)
        out = mx.fast.scaled_dot_product_attention(grouped(q), keys(k), keys(v), scale=scale, mask=mask)
        return mx.concatenate([main, out.transpose(1, 0, 2, 3).reshape(1, heads, g * m, -1)], axis=2)


def run(inner, ids: mx.array, taps: tuple = (), exits: tuple = EXITS):
    """The target's schedule with its internals exposed.

    Returns the final hidden rows, the captured tap rows, and for each exit v the state after v visits:
    the newest block (complete at every exit) and the block before it, both unit RMS.
    """
    h, blocks, tapped, states = inner.embed_norm(inner.embed(ids[None])), [], {}, {}
    prelude: tuple = ()
    bank = None
    for at, (idx, loop_pass) in enumerate(inner._schedule):
        if at in exits:
            states[at] = mx.concatenate([M._unit_rms(h.astype(mx.float32)), blocks[-1]], axis=-1)[0]
        if idx == CORE:
            if loop_pass == 0:
                prelude = (h, list(blocks))
            else:
                bank = (blocks[len(prelude[1]) + 1 :], M._unit_rms(h.astype(mx.float32)))
                h, blocks = prelude[0], list(prelude[1])
        if at in taps:
            tapped[at] = h[0]
        h = visit(inner, idx, h, blocks, bank if loop_pass else None)
        mx.eval(h, tapped, states)
    assert CORE_END == 18
    out = inner._readout(h, blocks)[0]
    if 48 in taps:
        tapped[48] = out
    return out, tapped, states
