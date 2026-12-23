"""Reference texts and distributions, the noise floor of the measurement, and the quality budget (oQ4e).

usage: cut_ref.py [gen:SET,...] [ref] [floor] [stats]   on the original weights, loaded once
       cut_ref.py budget                             on oQ4e
"""

import json
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from cut_data import benchmark, calibration, evaluation, long_context
from cut_lib import OUT, Meter, encode, generate, load_sets
from cut_stats import collect
from mlx_lm.tokenizer_utils import load as load_tokenizer
from probe import TARGET, M, load_target

SETS = {"bench": benchmark, "eval": evaluation, "calibration": calibration, "long": long_context}
EVALUATED = ("bench", "eval", "long")
COUNT = {"bench": 192, "eval": 192, "calibration": 128, "long": 192}


def load_omlx():
    folder = TARGET.parent / "omlx"
    config = json.loads((folder / "config.json").read_text())
    config.pop("vision_config")
    model = M.Model(M.ModelArgs.from_dict(config))
    weights = {}
    for part in sorted(folder.glob("model-*.safetensors")):
        weights |= {k: v for k, v in mx.load(str(part)).items() if not k.startswith("vision_tower")}
    quant = config["quantization"]

    def spec(path, module):
        return quant.get(path, False) if hasattr(module, "to_quantized") else False

    nn.quantize(model, quant["group_size"], quant["bits"], class_predicate=spec)
    model.load_weights(list(weights.items()), strict=True)
    model.eval()
    mx.eval(model.parameters())
    return model


def write_tokens(model, names: list[str]) -> None:
    tokenizer = load_tokenizer(TARGET)
    for name in names:
        out, begin = {}, time.time()
        for at, (key, prompt) in enumerate(encode(tokenizer, SETS[name]()).items()):
            seed = None if name in ("bench", "long") else at
            ids = generate(model, prompt, COUNT[name], seed)
            out[key] = {"prompt": len(prompt), "ids": ids}
            print(key, len(prompt), len(ids) - len(prompt), repr(tokenizer.decode(ids[-24:])), flush=True)
            (OUT / f"tokens-{name}.json").write_text(json.dumps(out))
        print(name, round(time.time() - begin, 1), "s")


def reference(model) -> None:
    meter = Meter(model, load_sets(*EVALUATED))
    parts = meter.make_reference()
    print("reference positions", {k: len(v[0]) for k, v in parts.items()})
    print("mass outside the top 256:", float(np.mean([np.exp(p[2]).mean() for p in parts.values()])))
    arrays = {f"{k}/{i}": a for k, v in parts.items() for i, a in enumerate(v)}
    np.savez(OUT / "reference.npz", allow_pickle=False, **arrays)


def check(model, label: str, batch: int = 4) -> None:
    for sets in (EVALUATED[:2], EVALUATED[2:]):
        meter = Meter(model, load_sets(*sets), batch=batch)
        meter.load_reference()
        meter.measure(label, sets=list(sets))


def main() -> None:
    modes = sys.argv[1:]
    if modes == ["budget"]:
        check(load_omlx(), "oQ4e")
        return
    model = load_target()
    for mode in modes:
        begin = time.time()
        if mode.startswith("gen:"):
            write_tokens(model, mode[4:].split(","))
        elif mode == "ref":
            reference(model)
        elif mode == "floor":
            check(model, "original")
            # The same weights with another batch shape: rounding only.
            check(model, "original, one prompt at a time", batch=1)
        elif mode == "stats":
            collect(model)
        print(mode, round(time.time() - begin, 1), "s, peak", round(mx.get_peak_memory() / 1e9, 1), "GB", flush=True)
        mx.clear_cache()


if __name__ == "__main__":
    main()
