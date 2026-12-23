"""Turns drafter and exit-probe scores into calibrated acceptance probabilities (CPU only).

Model: u = a * draft + b * probe + c * noise over the 16 candidates, times the chance that the target's token is among
them, a logistic in the top log-share and in "first drafted position". Fitted per temperature and exit on half A of the
benchmark prompts; quality is printed for half B and the held-out prompts.
usage: uv run python tools/research/draft_calib.py
"""

import json
from pathlib import Path

import numpy as np

OUT = Path.home() / ".cache/ink-metal/research/draft"
EXITS = ("12", "18", "24", "30", "36", "42")


def log_softmax(u: np.ndarray) -> np.ndarray:
    u = u - u.max(-1, keepdims=True)
    return u - np.log(np.exp(u).sum(-1, keepdims=True))


def log_prob(w, draft, probe, noise, depth) -> np.ndarray:
    """Log probability that each candidate is the target's token."""
    share = log_softmax(w[0] * draft + (w[1] * probe if probe is not None else 0) + w[2] * noise)
    inside = w[3] + w[4] * share.max(-1) + w[5] * (depth == 1)
    return share - np.logaddexp(0, -inside)[..., None]


def nll(w, y, *features) -> float:
    lp = log_prob(w, *features)
    inside = y >= 0
    hit = np.take_along_axis(lp, np.maximum(y, 0)[:, None], -1)[:, 0]
    missing = np.log(np.maximum(1 - np.exp(lp).sum(-1), 1e-6))
    return -np.where(inside, hit, missing).mean()


def fit(y, *features) -> np.ndarray:
    """Gauss-Newton-free: plain descent with a numeric gradient and BFGS updates."""
    w, h = np.array([0.8, 0.2 if features[1] is not None else 0.0, 0.8, 2.0, 1.0, 0.0]), np.eye(6)

    def grad(w):
        return np.array([(nll(w + e, y, *features) - nll(w - e, y, *features)) / 2e-4 for e in 1e-4 * np.eye(6)])

    f, g = nll(w, y, *features), grad(w)
    for _ in range(60):
        step, size = -h @ g, 1.0
        while size > 1e-6 and nll(w + size * step, y, *features) > f + 1e-4 * size * (g @ step):
            size /= 2
        new = w + size * step
        f_new, g_new = nll(new, y, *features), grad(new)
        s, d = new - w, g_new - g
        if s @ d > 1e-12:
            rho, eye = 1 / (s @ d), np.eye(6)
            h = (eye - rho * np.outer(s, d)) @ h @ (eye - rho * np.outer(d, s)) + rho * np.outer(s, s)
        done, w, f, g = abs(f - f_new) < 1e-9, new, f_new, g_new
        if done:
            break
    return w


def half_a(names) -> np.ndarray:
    """Every other benchmark prompt, both temperatures. Held-out prompts are never in it."""
    bench = list(dict.fromkeys(n.split("|")[0] for n in names if not n.startswith("h-")))
    return np.array([n.split("|")[0] in bench[::2] for n in names])


def auc(score, label) -> float:
    order = np.argsort(score, kind="stable")
    rank = np.empty(len(score))
    rank[order] = np.arange(len(score))
    good = label.sum()
    return float((rank[label].sum() - good * (good - 1) / 2) / (good * (len(label) - good)))


def main() -> None:
    d = np.load(OUT / "path.npz")
    names, stream, y, depth = d["names"], d["stream"].ravel(), d["y"].ravel(), d["depth"].ravel()
    get = {k: d[k].reshape(-1, 16).astype(np.float32) for k in ("draft", "noise", *EXITS)}
    in_a, held = half_a(names)[stream], np.array([n.startswith("h-") for n in names])[stream]
    warm = np.array([n.endswith("|1") for n in names])[stream]
    calib: dict[str, dict] = {}
    for t in (0, 1):
        for key in ("draft", "mode", *EXITS):  # "mode": the drafter does not know the target's noise
            part = in_a & (warm == t)

            def features(rows, key=key):
                probe = None if key in ("draft", "mode") else get[key][rows]
                noise = get["noise"][rows]
                return get["draft"][rows], probe, noise * (key != "mode"), depth[rows]

            w = fit(y[part], *features(part))
            calib.setdefault(str(t), {})[key] = [round(float(x), 5) for x in w]
            line = []
            for test in (part, ~in_a & ~held & (warm == t), held & (warm == t)):
                lp = log_prob(w, *features(test))
                best = lp.argmax(-1)
                ok = best == y[test]
                line.append(f"nll {nll(w, y[test], *features(test)):.3f} top1 {ok.mean():.3f}")
                line.append(f"auc {auc(lp.max(-1), ok):.3f} |")
            print(f"T={t} {key:5s}", np.round(w, 2).tolist(), *line)
    (OUT / "calib.json").write_text(json.dumps(calib))


if __name__ == "__main__":
    main()
