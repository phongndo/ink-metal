"""Generates the token streams of the study: every prompt, greedy and at temperature 1 with shared noise.

Resumable: each run stops after 220 s and keeps what it has in ids.json (token ids only).
usage: python3 tools/guard.py --cool 40 -- ~/.cache/ink-metal/omlx-env/bin/python tools/research/draft_gen.py [tokens]
"""

import json
import sys
import time

import mlx.core as mx
import numpy as np
from draft_common import FIT, HELD_OUT, OUT, DFlash2, bench_prompts, generate
from mlx_lm.tokenizer_utils import load as load_tokenizer
from probe import TARGET, load_target


def main() -> None:
    t0, count = time.time(), int(sys.argv[1]) if len(sys.argv) > 1 else 224
    path = OUT / "ids.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    model, tokenizer = load_target(), load_tokenizer(TARGET)
    drafter = DFlash2(model)
    for kind, prompts in (("bench", bench_prompts()), ("held", HELD_OUT), ("fit", FIT)):
        for name, text in prompts.items():
            for temperature in (0.0, 1.0):
                key = f"{name}|{temperature:g}"
                if key in done or time.time() - t0 > 220:
                    continue
                prompt = tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True)
                ids, steps = generate(model, drafter, prompt, count, temperature)
                done[key] = {"kind": kind, "prompt": len(prompt), "ids": ids, "steps": steps}
                print(key, len(ids) - len(prompt), f"{np.mean(steps):.2f}", flush=True)
                path.write_text(json.dumps(done))
                mx.clear_cache()
    print(len(done), "streams,", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
