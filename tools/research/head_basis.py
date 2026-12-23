"""Fits the axes of the output states that src/head.cpp screens tokens with, on text the model wrote.

Every row after a prompt gives a state of the target, and every eighth one a block of the drafter's. The basis holds,
for the mean of both models' second moments after scaling each state to unit length: a factor per axis for its int8
values, the energy along each axis, the energy beyond the axes in each column, and the axes. States stay in memory.
usage: ~/.cache/ink-metal/omlx-env/bin/python tools/research/head_basis.py OUT TOKENS.json[:PREFIX] ...
TOKENS.json maps names to {"prompt": length, "ids": [...]}; with a prefix only the names that start with it are used.
"""

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from draft_common import TAPS, DFlash2
from probe import load_target

AXES, HIDDEN = 128, 2304


def moment(x) -> np.ndarray:
    """Sum of the outer products of the rows, each scaled to unit length."""
    rows = np.array(x.astype(mx.float32)).reshape(-1, HIDDEN)
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    return (rows.T @ rows).astype(np.float64)


def basis(second: np.ndarray) -> bytes:
    energy, axes = np.linalg.eigh(second)
    energy, axes = energy[::-1][:AXES], axes[:, ::-1][:, :AXES]
    unit = np.abs(axes).max(0) / 127
    outside = np.eye(HIDDEN) - axes @ axes.T
    left = np.diag(outside @ second @ outside)
    floats = np.concatenate([unit, energy, left / left.mean()]).astype("<f4")
    print(f"energy along the axes: {energy.sum() / np.trace(second):.3f}")
    return floats.tobytes() + np.rint(axes / unit).astype(np.int8).T.tobytes()


def main() -> None:
    streams = {}
    for name in sys.argv[2:]:
        path, _, prefix = name.partition(":")
        for key, value in json.loads(Path(path).read_text()).items():
            if key.startswith(prefix):
                streams[tuple(value["ids"])] = value["prompt"]
    model = load_target()
    drafter = DFlash2(model)
    second, count = np.zeros((2, HIDDEN, HIDDEN)), [0, 0]
    for n, (stream, prompt) in enumerate(streams.items()):
        began, ids = time.time(), np.array(stream)
        taps: dict = dict.fromkeys(TAPS)
        states = model.model(mx.array(ids[None]), None, None, capture=taps)[0]
        mx.eval(states, taps)
        at = np.arange(prompt + n % 8, len(ids) - 1, 8)
        context = drafter.context(mx.concatenate([taps[t][0] for t in TAPS], axis=-1), 0)
        drafts, _ = drafter.block(mx.array(ids[at]), mx.array(at), context)
        for i, x in enumerate((states[prompt - 1 : -1], drafts)):
            second[i] += moment(x)
            count[i] += x.size // HIDDEN
        mx.clear_cache()
        time.sleep(min(0.35 * (time.time() - began), 3))  # keeps the chip cool
    Path(sys.argv[1]).write_bytes(basis((second[0] / count[0] + second[1] / count[1]) / 2))
    print(f"{len(streams)} streams, {count[0]} states of the target, {count[1]} of the drafter")
    print(f"peak {mx.get_peak_memory() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
