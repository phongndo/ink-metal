"""Fine-tunes the DFlash2 drafter on the target's own greedy answers.

The loss follows what drafting pays for: a token counts only if all tokens before it in the block are right, so its
cross entropy is weighted by the drafter's own chance of getting there. The head, the embeddings and the selector's
codebooks stay as they are. Data: tune.txt from tune_prompts.py and draft_text.cpp; every 25th text only validates, and
the texts of ids.json that are not benchmark prompts are a second check. States stay in RAM; only the result is saved.
usage: python3 tools/guard.py --cool 60 --minutes N -- ~/.cache/ink-metal/omlx-env/bin/python \
    tools/research/tune_train.py SECONDS RATE OUTPUT_FOLDER
"""

import json
import math
import shutil
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from draft_check import chain_steps
from draft_common import BLOCK, CAP, DRAFT, OUT, TAPS, VOCAB, DFlash2
from mlx.utils import tree_flatten, tree_map
from probe import load_target

ANCHORS, FLOOR, AUX, WARMUP, CLIP = 48, 0.2, 0.2, 40, 1.0
BATCH, KEEP = 4, 0.99  # texts per step; the result is a running average of the weights
FROZEN = ("predecessor_codebook", "successor_codebook")


def load_texts() -> tuple[list, list, list]:
    lines = [line.split() for line in (OUT / "tune.txt").read_text().splitlines()]
    texts = [(int(p), [int(t) for t in ids]) for _, p, *ids in lines if len(ids) - int(p) > 4 * BLOCK]
    old = json.loads((OUT / "ids.json").read_text())
    other = [(s["prompt"], s["ids"]) for k, s in old.items() if s["kind"] != "bench" and k.endswith("0")]
    return [t for i, t in enumerate(texts) if i % 25], texts[::25], other


def main() -> None:
    seconds, rate, folder = float(sys.argv[1]), float(sys.argv[2]), Path(sys.argv[3])
    t0, rng = time.time(), np.random.default_rng(3)
    model = load_target()
    sets = load_texts()
    print([len(s) for s in sets], "texts", sum(len(i) - p for p, i in sets[0]), "answer tokens", flush=True)
    states = []
    for texts in sets:
        for _, ids in texts:
            out = model.forward(mx.array([ids]), None, capture_layer_ids=TAPS)
            states.append(mx.concatenate(out.hidden_states, axis=-1)[0].astype(mx.float16))
            mx.eval(states[-1])
    train, check, other = (
        [(p, ids, states[at + i]) for i, (p, ids) in enumerate(texts)]
        for texts, at in zip(sets, (0, len(sets[0]), len(sets[0]) + len(sets[1])), strict=True)
    )
    del states
    model.model.layers = []
    mx.clear_cache()
    print(f"states {time.time() - t0:.0f}s, {mx.get_active_memory() / 1e9:.1f} GB in use", flush=True)
    drafter = DFlash2(model)
    fixed = {k: v for k, v in drafter.w.items() if k.endswith(FROZEN)}
    weights = {k: v for k, v in drafter.w.items() if k not in fixed}
    codes = {k.rsplit(".", 1)[-1]: v[:VOCAB].astype(mx.float32) for k, v in fixed.items()}

    def loss(w, taps, anchors, positions, answer):
        drafter.w = w | fixed
        h, logits = drafter.block(anchors, positions, drafter.context(taps, 0))
        z = h @ w["candidate_selector.hidden_projection.weight"].T
        before = mx.concatenate([anchors[:, None], answer[:, :-1]], axis=1)
        full = CAP * mx.tanh((logits + (codes[FROZEN[0]][before] * z) @ codes[FROZEN[1]].T) / CAP)
        raw = CAP * mx.tanh(logits / CAP)

        def right(s):
            return mx.take_along_axis(s, answer[..., None], -1)[..., 0] - mx.logsumexp(s, axis=-1)

        odds = right(full)
        reach = mx.cumsum(odds, axis=1) - odds
        weight = mx.stop_gradient(FLOOR + mx.exp(reach))
        return -(weight * (odds + AUX * right(raw))).sum() / anchors.shape[0]

    first: list[np.ndarray] = []

    def report(label: str) -> float:
        """Accepted tokens a step, and the change since the first report with its standard error over the texts."""
        found, words = [], []
        for i, texts in enumerate((check, other)):
            means = np.array([np.mean(chain_steps(drafter, taps, ids, p, False)) for p, ids, taps in texts])
            if len(first) == i:
                first.append(means)
            change = means / first[i] - 1
            found.append(float(means.mean()))
            words.append(
                f"{found[i]:.3f} ({100 * change.mean():+.1f} +- {100 * change.std() / len(means) ** 0.5:.1f}%)"
            )
        print(f"{time.time() - t0:5.0f}s {label}: {words[0]} accepted a step, other texts {words[1]}", flush=True)
        mx.clear_cache()
        return found[0]

    best, kept, average = report("before"), dict(weights), dict(weights)
    begin, spent, step, losses = time.time(), 0.0, 0, []
    adam, step_of = optim.AdamW(rate, betas=(0.9, 0.95), weight_decay=0.0), mx.value_and_grad(loss)
    last, order = begin, []
    while spent < seconds:
        total = None
        for _ in range(BATCH):
            order = order or rng.permutation(len(train)).tolist()
            prompt, ids, taps = train[order.pop()]
            at = np.arange(prompt, len(ids) - BLOCK + 1)
            at = np.sort(rng.choice(at, min(ANCHORS, len(at)), replace=False))
            text = np.array(ids)
            value, grads = step_of(
                weights, taps, mx.array(text[at]), mx.array(at), mx.array(text[at[:, None] + np.arange(1, BLOCK)])
            )
            total = grads if total is None else tree_map(mx.add, total, grads)
            mx.eval(value, total)
            losses.append(value.item())
        grads, _ = optim.clip_grad_norm(tree_map(lambda g: g / BATCH, total), CLIP)
        adam.learning_rate = rate * min(1, (step + 1) / WARMUP) * 0.5 * (1 + math.cos(math.pi * spent / seconds))
        weights = adam.apply_gradients(grads, weights)
        keep = min(KEEP, (step + 1) / (step + 10))
        average = {k: keep * v + (1 - keep) * weights[k] for k, v in average.items()}
        mx.eval(weights, average, adam.state)
        step, spent = step + 1, time.time() - begin
        if time.time() - last > 400 or spent >= seconds:
            drafter.w = average | fixed
            now = report(f"step {step}, loss {np.mean(losses[-400:]):.3f}")
            if now > best:
                best, kept = now, dict(average)
            last = time.time()
    raw = mx.load(str(DRAFT / "model.safetensors"))
    result = {k: kept[k].astype(v.dtype) if k in kept else v for k, v in raw.items()}
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(DRAFT / "config.json", folder)
    mx.save_safetensors(str(folder / "model.safetensors"), result, metadata={"format": "mlx"})
    print(f"best {best:.3f}; {len(tree_flatten(result))} tensors, peak {mx.get_peak_memory() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
