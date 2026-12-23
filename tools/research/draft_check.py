"""Validates the two drafters: published acceptance, plus wrong variants that must be worse.

usage: python3 tools/guard.py --cool 40 -- ~/.cache/ink-metal/omlx-env/bin/python tools/research/draft_check.py
"""

import time

import mlx.core as mx
import numpy as np
from draft_common import BLOCK, TAPS, VOCAB, DFlash2, DSpark, bench_prompts, generate, gumbel
from mlx_lm.tokenizer_utils import load as load_tokenizer
from probe import TARGET, load_target


def taps_of(model, ids, layers):
    out = model.forward(mx.array([ids]), None, capture_layer_ids=layers)
    taps = mx.concatenate(out.hidden_states, axis=-1)[0]
    mx.eval(taps)
    return taps


def chain_steps(drafter, taps, ids, start, noise, window=2048):
    """Teacher-forced accepted tokens per step at every fourth position."""
    kv, total = drafter.context(taps, 0), []
    for lo in range(start, len(ids) - BLOCK, 64):
        at = np.arange(lo, min(lo + 64, len(ids) - BLOCK), 4)
        anchors, positions = mx.array(np.array(ids)[at]), mx.array(at)
        tokens, raw, z = drafter.candidates(*drafter.block(anchors, positions, kv, window))
        table = drafter.score_table(anchors, tokens, raw, z)
        if noise:
            depth = mx.arange(1, BLOCK)[None, :, None, None]
            table = table + gumbel(positions[:, None, None, None] + depth, tokens[:, :, None], mx)
        best, tokens = np.array(mx.argmax(table, axis=-1)), np.array(tokens)
        for row, p in enumerate(at):
            prev, n = 0, 0
            while n < BLOCK - 1:
                prev = best[row, n, prev]
                if tokens[row, n, prev] != ids[p + 1 + n]:
                    break
                n += 1
            total.append(n + 1)
    return total


def main() -> None:
    t0 = time.time()
    model, tokenizer = load_target(), load_tokenizer(TARGET)
    drafter, spark = DFlash2(model), DSpark(model)
    variants = {"8-bit": DFlash2(model, (8, 64)), "4-bit": DFlash2(model, (4, 32))}
    variants["no embed_norm"] = DFlash2(model, embed_norm=False)
    print(f"load {time.time() - t0:.0f}s", flush=True)
    names = ["code", "math", "chat", "code-sql"]
    result: dict[tuple, list] = {}
    for name in names:
        text = bench_prompts()[name]
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True)
        for temperature in (0.0, 1.0):
            t1 = time.time()
            ids, steps = generate(model, drafter, prompt, 224, temperature)
            made = len(ids) - len(prompt)
            print(
                f"{name} T={temperature} {made} tokens {np.mean(steps):.2f}/step {made / (time.time() - t1):.0f} tok/s"
            )
            taps, start = taps_of(model, ids, TAPS), len(prompt)
            noise = bool(temperature)

            def add(key, values, temperature=temperature):
                result.setdefault((key, temperature), []).extend(values)

            add("DFlash2 jumps", steps)
            add("DFlash2 every 4th", chain_steps(drafter, taps, ids, start, noise))
            for key, other in variants.items():
                add(key, chain_steps(other, taps, ids, start, noise))
            add("taps one visit late", chain_steps(drafter, taps_of(model, ids, [6, 24, 42, 48]), ids, start, noise))
            add("taps one visit early", chain_steps(drafter, taps_of(model, ids, [4, 22, 40, 48]), ids, start, noise))
            at = np.arange(start, len(ids) - BLOCK, 4)
            for lo in range(0, len(at), 16):
                p = mx.array(at[lo : lo + 16])
                g = None
                if noise:
                    g = gumbel(p[:, None, None] + mx.arange(1, BLOCK)[None, :, None], mx.arange(VOCAB)[None, None], mx)
                chain = np.array(spark.chain(mx.array(np.array(ids)[at[lo : lo + 16]]), p, taps, g))
                good = chain == np.array(ids)[at[lo : lo + 16, None] + np.arange(1, BLOCK)]
                add("DSpark every 4th", (np.cumprod(good, axis=1).sum(1) + 1).tolist())
            mx.clear_cache()
    for (key, temperature), values in sorted(result.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        print(f"T={temperature} {key:24s} {np.mean(values):.2f}  n={len(values)}")
    print(f"total {time.time() - t0:.0f}s peak {mx.get_peak_memory() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
