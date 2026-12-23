"""Writes what the original weights compute, for tests/forward.cpp to compare against.

usage: ~/.cache/ink-metal/omlx-env/bin/python tools/research/reference.py TOKENS.json KEY OUT.bin [float32]
TOKENS.json maps a key to {"prompt": length, "ids": prompt and the model's own answer}. The model is only predictable
on text it would write itself: elsewhere the smallest rounding difference changes expert choices and the output.
Layout (little endian): u32 rows, prompt, k, traced; u32 token[rows]; u32 top[rows][k]; f32 logprob[rows][k];
f32 state[48][traced][2304]: the partial sum entering each layer visit, for the last `traced` rows.
"""

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from probe import load_target

TOP, TRACED = 128, 24


def main() -> None:
    entry = json.loads(Path(sys.argv[1]).read_text())[sys.argv[2]]
    model = load_target(mx.float32 if sys.argv[4:] == ["float32"] else None)
    ids = entry["ids"]
    out = model.forward(mx.array([ids]), None, capture_layer_ids=list(range(48)))
    logprob = out.logits[0].astype(mx.float32)
    logprob = logprob - mx.logsumexp(logprob, axis=-1, keepdims=True)
    order = mx.argpartition(-logprob, TOP, axis=-1)[:, :TOP]
    top = mx.take_along_axis(logprob, order, axis=-1)
    states = mx.stack([h[0, -TRACED:].astype(mx.float32) for h in out.hidden_states])
    mx.eval(order, top, states)
    head = np.array([len(ids), entry["prompt"], TOP, TRACED, *ids], dtype=np.uint32)
    with Path(sys.argv[3]).open("wb") as f:
        for part in (head, np.array(order, dtype=np.uint32), np.array(top), np.array(states)):
            f.write(part.tobytes())
    print(sys.argv[2], len(ids), "tokens")


if __name__ == "__main__":
    main()
