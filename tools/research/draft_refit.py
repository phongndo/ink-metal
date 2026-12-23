"""Fits the ten constants of Calibration in src/tree.hpp on recorded texts that are not benchmark prompts (CPU only).

First the chance that the target's token is among the drafter's candidates and which one it is, then a correction per
node. Fitted on the "f-" and "tune-" texts, checked on "h-" and "test-". Data: tables/ from draft_tables.py.
usage: .venv/bin/python tools/research/draft_refit.py
"""

import json

import numpy as np
from draft_noise import logistic
from draft_policy import COLD, OUT, WARM, Data, gumbel, loss


def nodes(d: Data, texts: list[int]) -> dict[str, np.ndarray]:
    """Every node on the target's path within the drafter's reach, one row each."""
    out: dict[str, list] = {k: [] for k in ("score", "noise", "right", "depth")}
    for i in texts:
        ids, first = d.text(i), int(d.prompt[i])
        for a in range(len(ids) - 1 - first):
            rank = 0
            for depth in range(min(7, len(ids) - 1 - first - a)):
                at, table = first + a + 1 + depth, d.table[d.row[i] + a, depth, rank]
                if table.min() == 255:
                    break
                among = d.tokens[d.row[i] + a, depth]
                here = np.flatnonzero(among == ids[at])
                rank = int(here[0]) if len(here) else -1
                out["score"].append(table / -16.0)
                out["noise"].append(gumbel(at, among))
                out["right"].append(rank)
                out["depth"].append(depth)
                if rank < 0:
                    break
    return {k: np.array(v) for k, v in out.items()}


def log_probs(w: np.ndarray, n: dict[str, np.ndarray], warm: int) -> np.ndarray:
    """log-probability of each candidate; w = score, noise, inside, inside_top, inside_first."""
    u = w[0] * n["score"] + (w[1] * n["noise"] if warm else 0)
    top = u.max(-1, keepdims=True)
    total = np.log(np.exp(u - top).sum(-1, keepdims=True))
    inside = w[2] - w[3] * total + w[4] * (n["depth"][:, None] == 0)
    return np.minimum(u - top - total - np.logaddexp(0, -inside), -1e-4)


def surprise(w: np.ndarray, n: dict[str, np.ndarray], warm: int) -> float:
    p, right = log_probs(w, n, warm), n["right"]
    missed = np.log(np.maximum(-np.expm1(np.log(np.exp(p).sum(-1)).clip(max=-1e-6)), 1e-6))
    return float(-np.where(right >= 0, p[np.arange(len(p)), right], missed).mean())


def newton(n: dict[str, np.ndarray], warm: int, start: np.ndarray) -> np.ndarray:
    """Damped Newton steps with numerical derivatives; at temperature 0 the noise has no effect and stays."""
    w, free, step = start.copy(), [0, 1, 2, 3, 4] if warm else [0, 2, 3, 4], 1e-3
    unit = np.eye(5)[free] * step
    for _ in range(30):
        now = surprise(w, n, warm)
        up, down = (np.array([surprise(w + s * e, n, warm) for e in unit]) for s in (1, -1))
        slope = (up - down) / (2 * step)
        curve = np.diag((up + down - 2 * now) / step**2)
        for i in range(len(free)):
            for j in range(i):
                both = surprise(w + unit[i] + unit[j], n, warm) - up[i] - up[j] + now
                curve[i, j] = curve[j, i] = both / step**2
        move = -np.linalg.solve(curve + 1e-6 * np.eye(len(free)), slope)
        size = 1.0
        while size > 1e-3 and surprise(w + size * move @ np.eye(5)[free], n, warm) >= now:
            size /= 2
        if size <= 1e-3:
            break
        w += size * move @ np.eye(5)[free]
    return w


def layer(w: np.ndarray, n: dict[str, np.ndarray], warm: int, least: float) -> tuple[np.ndarray, np.ndarray]:
    """Features and outcomes of the second fit, for every candidate that is at least this likely."""
    p = log_probs(w, n, warm)
    path, before = np.zeros(len(p)), 0.0
    for i, (depth, right) in enumerate(zip(n["depth"], n["right"], strict=True)):
        path[i] = before = 0.0 if depth == 0 else before
        before += p[i, right]
    columns = np.broadcast_arrays(
        p - np.log(-np.expm1(p)), path[:, None], n["depth"][:, None] == 0, n["depth"][:, None] + 1, np.ones((1, 1))
    )
    use = p > np.log(max(least, 1e-99))
    right = np.arange(16) == n["right"][:, None]
    return np.column_stack([c[use].astype(float) for c in columns]), right[use].astype(float)


def main() -> None:
    d, fitted = Data(), {}
    print(len(d.names), "texts")
    warm = np.array(WARM[:5])
    for t in (1, 0):
        tune, test = nodes(d, d.of("f tune", t)), nodes(d, d.of("h test", t))
        old = np.array((COLD, WARM)[t])
        first = newton(tune, t, old[:5].copy())
        if t:
            warm = first
        else:
            first[1] = warm[1]
        x, y = layer(first, tune, t, 0.005)
        fitted[t] = [*first, *logistic(x, y)]
        print(f"T={t} installed {old.tolist()}\n    refitted  {np.round(fitted[t], 4).tolist()}")
        print(f"    token surprise on test: {surprise(old[:5], test, t):.4f} -> {surprise(first, test, t):.4f}")
        (a, z), (b, y) = layer(old[:5], test, t, 0), layer(first, test, t, 0)
        print(f"    candidate loss on test: {loss(a @ old[5:], z):.4f} -> {loss(b @ np.array(fitted[t][5:]), y):.4f}")
    (OUT / "refit.json").write_text(json.dumps(fitted))


if __name__ == "__main__":
    main()
