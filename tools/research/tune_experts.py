"""Turns the experts of layers 20 to 23 from MXFP8 into NVFP4 with error correction (GPTQ), for a test in the engine.

The second moments of the inputs come from answers that the model wrote for tune_prompts.py; no benchmark or acceptance
text is among them. All experts of a layer share them: the rarely used ones see too few tokens for their own.
usage: CUT_DIR=. python3 tools/guard.py --cool 60 -- ~/.cache/ink-metal/omlx-env/bin/python \
    tools/research/tune_experts.py EVERY_NTH_TEXT OUTPUT.safetensors
"""

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from cut_gptq import carrier, corrected, factor, moments, output_error
from cut_lib import dequantized
from cut_quant import NVFP4_DENOMINATOR, nvfp4
from probe import load_target

LAYERS, EXPERTS, AT_ONCE = range(20, 24), 128, 8


def save(path: str, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    """Safetensors with every tensor at a multiple of 256 bytes, as the GPU reads them in place."""
    header, at = {}, 0
    for name, (dtype, value) in tensors.items():
        header[name] = {"dtype": dtype, "shape": value.shape, "data_offsets": [at, at + value.nbytes]}
        at += -(-value.nbytes // 256) * 256
    text = json.dumps(header).encode()
    text += b" " * (-(len(text) + 8) % 256)
    with Path(path).open("wb") as f:
        f.write(len(text).to_bytes(8, "little") + text)
        for _, value in tensors.values():
            f.write(value.tobytes() + b"\0" * (-value.nbytes % 256))


def main() -> None:
    t0, texts = time.time(), {}
    for line in (
        (Path.home() / ".cache/ink-metal/research/draft/tune.txt").read_text().splitlines()[:: int(sys.argv[1])]
    ):
        name, prompt, *ids = line.split()
        texts[name] = {"prompt": int(prompt), "ids": [int(t) for t in ids]}
    model = load_target()
    found = moments(model, texts, ("mlp",))
    print(f"{sum(len(t['ids']) for t in texts.values())} tokens, {time.time() - t0:.0f}s", flush=True)
    out: dict[str, tuple[str, np.ndarray]] = {}
    for layer in LAYERS:
        h = found[("mlp", layer)]
        prepared, own, errors = factor(h), model.model.layers[layer].mlp.experts, []
        for name in ("w13", "w2"):
            parts = []
            for at in range(0, EXPERTS, AT_ONCE):
                w = dequantized(getattr(own, name), slice(at, at + AT_ONCE)).astype(mx.float32)
                if name == "w2":
                    codes, scale, most = nvfp4(w)
                else:
                    made = [corrected(w[i], "nvfp4", 4, 16, h, prepared) for i in range(AT_ONCE)]
                    errors += [output_error(w[i], q, h) for i, (q, *_) in enumerate(made)]
                    packed = [carrier(*m, "nvfp4", 4) for m in made]
                    codes, scale, most = (mx.stack([p[k].reshape(p[k].shape) for p in packed]) for k in range(3))
                    most = most.reshape(-1)
                mx.eval(codes, scale, most)
                parts.append((np.array(codes.view(mx.uint8)), np.array(scale), np.array(most.astype(mx.float32))))
                mx.clear_cache()
            codes, scale, most = (np.concatenate([p[k] for p in parts]) for k in range(3))
            key = f"model.llm.layers.{layer}.mlp.experts.{name}_weight"
            out[key], out[key + "_scale"] = ("U8", codes), ("F8_E4M3", scale)
            out[key + "_amax"] = ("F32", most)
            out[key + "_outer_scale_denominator"] = ("F32", np.array([NVFP4_DENOMINATOR], np.float32))
        shapes = [v.shape for k, (_, v) in out.items() if f".{layer}." in k]
        print(layer, f"output error of w13 {np.mean(errors):.1e}", shapes, f"{time.time() - t0:.0f}s", flush=True)
    save(sys.argv[2], out)
    print(f"peak {mx.get_peak_memory() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
