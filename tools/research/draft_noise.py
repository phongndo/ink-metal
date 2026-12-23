"""Three ways to propose a chain when the target samples at temperature 1 (CPU only).

mode       the drafter's best token; accepted when the target happens to sample it
rejection  the drafter samples from its own distribution q; standard rejection accepts with min(1, p / q)
shared     drafter and target add the same noise to their scores and both take the argmax

All three leave the output an exact sample. A recorded stream is one such sample, so under rejection a stream token x
was an accepted draft with probability min(1, q(x) / p(x)); that is what the replay draws.
Fixed chains first; then chains whose length follows each way's own calibrated confidence, at the base cost constants.
usage: uv run python tools/research/draft_noise.py
"""

import json

import numpy as np
from draft_calib import OUT, half_a, log_prob, log_softmax

NEW = np.array([4.53, 3.54, 2.87, 2.52, 1.99, 1.85, 1.84])  # new experts per visit by node rank, draft_replay.py


def walk(ok: np.ndarray, stream: np.ndarray, drafts: int) -> float:
    """Accepted tokens per step over consecutive steps; ok [positions, 7], streams contiguous."""
    run = np.cumprod(ok[:, :drafts], axis=1).sum(1) + 1
    tokens = steps = 0
    for s in np.unique(stream):
        lengths = run[stream == s]
        for start in range(4):
            at = start
            while at < len(lengths):
                tokens, steps, at = tokens + lengths[at], steps + 1, at + lengths[at]
    return tokens / steps


def sampled(scores, target, y, truth, heat, rng):
    """Draft tokens under rejection, given that the stream's token came out: (accepted, drafted candidate)."""
    logq = log_softmax(scores / heat)
    of_y = np.take_along_axis(logq, np.maximum(y, 0)[..., None], -1)[..., 0]
    ok = rng.random(y.shape) < np.where(y >= 0, np.exp(np.minimum(of_y - truth, 0)), 0)
    refused = np.maximum(np.exp(logq) - np.exp(target), 1e-12)  # a rejected draft follows (q - p)+
    x = (np.cumsum(refused, -1) < rng.random((*y.shape, 1)) * refused.sum(-1, keepdims=True)).sum(-1)
    return ok, np.where(ok, y, np.minimum(x, 15)), logq


def logistic(x, y) -> np.ndarray:
    w = np.zeros(x.shape[1])
    for _ in range(25):
        q = 1 / (1 + np.exp(-x @ w))
        w += np.linalg.solve((x.T * (q * (1 - q))) @ x + 1e-3 * np.eye(len(w)), x.T @ (y - q) - 1e-3 * w)
    return w


def adaptive(ok, features, stream, fit, parts) -> list[tuple[float, float, float]]:
    """Chains cut where joint probability stops paying: (accepted, rows, tok/s) per part, constants tuned on `fit`.

    Past the first wrong draft the confidences are those of the true path; that is the same for all three ways.
    """
    before = np.cumprod(np.concatenate([np.ones((len(ok), 1), int), ok[:, :-1]], axis=1), axis=1).astype(bool)
    raw, x = np.zeros(len(ok)), []
    for k in range(7):  # features of depth k, the confidence of the path above, depth
        lp = features[0][:, k]
        x.append(np.stack([*(f[:, k] for f in features), raw, np.full(len(ok), k == 0), np.full(len(ok), k)], 1))
        x[-1] = np.concatenate([x[-1], np.ones((len(ok), 1))], 1)
        raw = raw + np.minimum(lp, 0)
    x = np.stack(x, 1)
    w = logistic(x[fit][before[fit]], ok[fit][before[fit]].astype(float))
    joint = np.cumprod(1 / (1 + np.exp(-x @ w)), axis=1)
    ms = 0.15 + 4.48 / 220 * 48 * NEW
    total = np.concatenate([[0], np.cumsum(ms)]) + 9.09 + 0.15 + 4.48 / 220 * 48 * 8
    right = np.cumprod(ok, axis=1)

    def play(rate, rows):
        gain = np.concatenate([np.zeros((len(ok), 1)), np.cumsum(joint - rate * ms, axis=1)], axis=1)
        n, tokens, steps, spent, drafted = gain.argmax(1), 0, 0, 0.0, 0
        got = np.concatenate([np.zeros((len(ok), 1), int), np.cumsum(right, axis=1)], axis=1)
        got = 1 + np.take_along_axis(got, n[:, None], 1)[:, 0]
        for s in np.unique(stream[rows]):
            own = np.flatnonzero(rows & (stream == s))
            for start in range(4):
                at = start
                while at < len(own):
                    i = own[at]
                    tokens, steps, at = tokens + got[i], steps + 1, at + got[i]
                    spent, drafted = spent + total[n[i]], drafted + n[i]
        return tokens / steps, 1 + drafted / steps, 1000 * tokens / spent

    rate = max((play(r, fit)[2], r) for r in np.arange(0.06, 0.16, 0.01))[1]
    return [play(rate, rows) for rows in parts]


def main() -> None:
    d, calib = np.load(OUT / "path.npz"), json.loads((OUT / "calib.json").read_text())
    names, stream = d["names"], d["stream"][:, 0]
    warm, held = (np.array([f(n) for n in names])[stream] for f in (lambda n: n.endswith("|1"), lambda n: n[1] == "-"))
    in_a, rng = half_a(names)[stream], np.random.default_rng(0)
    y, scores, noise = d["y"], d["draft"].astype(np.float32), d["noise"].astype(np.float32)
    truth, w = d["truth"].astype(np.float32), calib["1"]["draft"]
    hit = np.maximum(y, 0)[..., None]

    def rejection(heat, rounds=8):
        logq = np.take_along_axis(log_softmax(scores / heat), hit, -1)[..., 0]
        chance = np.where(y >= 0, np.exp(np.minimum(logq - truth, 0)), 0)
        return [rng.random(chance.shape) < chance for _ in range(rounds)]

    ways = {"mode": [scores.argmax(-1) == y]}
    ways |= {f"rejection, draft temperature {h}": rejection(h) for h in (0.7, 0.85, 1.0, 1.2)}
    ways["shared, raw score + noise"] = [(scores + noise).argmax(-1) == y]
    ways["shared, calibrated"] = [log_prob(w, scores, None, noise, d["depth"]).argmax(-1) == y]
    for label, oks in ways.items():
        line = [f"{label:32s}"]
        for part in (in_a, ~in_a & ~held, held):
            rows = part & warm
            got = [np.mean([walk(ok[rows], stream[rows], k) for ok in oks]) for k in (4, 7)]
            line.append(f"4 drafts {got[0]:.2f}, 7 drafts {got[1]:.2f} |")
        print(*line)
    parts, target = (in_a & warm, ~in_a & ~held & warm, held & warm), d["target"].astype(np.float32)
    lp = {k: log_prob(calib["1"][k], scores, None, noise * (k == "draft"), d["depth"]) for k in ("draft", "mode")}
    cases: dict[str, list] = {"mode": [(lp["mode"].argmax(-1) == y, (lp["mode"].max(-1),))]}
    cases["shared"] = [(lp["draft"].argmax(-1) == y, (lp["draft"].max(-1),))]
    for heat in (0.7, 0.85, 1.0):
        cases[f"rejection, {heat}"] = []
        for _ in range(4):
            ok, x, logq = sampled(scores, target, y, truth, heat, rng)
            own, best = np.take_along_axis(logq, x[..., None], -1)[..., 0], lp["mode"].max(-1)
            cases[f"rejection, {heat}"].append((ok, (best, own)))
    print("adaptive chains: accepted, rows, tok/s")
    for label, runs in cases.items():
        got = np.mean([adaptive(ok.astype(int), f, stream, parts[0], parts) for ok, f in runs], axis=0)
        print(f"{label:32s}", *(f"{a:.2f} {r:.1f} {t:.1f} |" for a, r, t in got))


if __name__ == "__main__":
    main()
