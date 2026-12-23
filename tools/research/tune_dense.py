"""Rounds the attention matrices to fewer bits with error correction (GPTQ), for a test in the engine.

Calibrated on answers that the model wrote for tune_prompts.py; no benchmark or acceptance text is among them. Writes
what the rounded matrices stand for, in BF16 and under their own names, so that the engine can load them instead.
usage: CUT_DIR=. python3 tools/guard.py --cool 60 -- ~/.cache/ink-metal/omlx-env/bin/python \
    tools/research/tune_dense.py BITS GROUP EVERY_NTH_TEXT OUTPUT.safetensors [LAYER,LAYER...]
"""

import sys
import time
from pathlib import Path

import mlx.core as mx
from cut_gptq import corrected, factor, moments, output_error
from cut_quant import symmetric
from probe import TARGET, load_target

SOURCES = {
    "q": ("wq_du.weight", "wr_du.weight", "gate_attn.weight"),
    "k": ("wk_dv.weight",),
    "v": ("wv_dv.weight",),
    "o": ("wo_ud.weight",),
}


def main() -> None:
    bits, group, nth, path = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    layers = [int(n) for n in sys.argv[5].split(",")] if len(sys.argv) > 5 else range(24)
    t0, texts = time.time(), {}
    for line in (Path.home() / ".cache/ink-metal/research/draft/tune.txt").read_text().splitlines()[::nth]:
        name, prompt, *ids = line.split()
        texts[name] = {"prompt": int(prompt), "ids": [int(t) for t in ids]}
    model = load_target()
    found = moments(model, texts, SOURCES)
    print(
        f"{len(texts)} texts, {sum(len(t['ids']) for t in texts.values())} tokens, {time.time() - t0:.0f}s", flush=True
    )
    del model
    mx.clear_cache()
    raw, out = mx.load(str(TARGET / "model-00001-of-00001.safetensors")), {}
    for layer in layers:
        words = []
        for kind, names in SOURCES.items():
            h = found[(kind, layer)]
            prepared = factor(h)
            for name in names:
                key = f"model.llm.layers.{layer}.attn.{name}"
                w = raw[key]
                q = corrected(w, "symmetric", bits, group, h, prepared)[0]
                codes, scale = symmetric(w, bits, group, mx.diagonal(h))
                plain = (codes.reshape(w.shape[0], -1, group) * scale[..., None]).reshape(w.shape)
                words.append(f"{name.split('.')[0]} {output_error(w, plain, h):.1e} -> {output_error(w, q, h):.1e}")
                out[key] = q.astype(mx.bfloat16)
                mx.eval(out[key])
        print(layer, "; ".join(words), f"{time.time() - t0:.0f}s", flush=True)
        mx.clear_cache()
    mx.save_safetensors(path, out, metadata={"format": "mlx"})
    print(f"peak {mx.get_peak_memory() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
