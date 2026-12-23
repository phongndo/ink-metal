"""Fits the constants of `Evidence` in src/tree.hpp: how far to trust what followed the last time a text was like this.

Each line of the log is one token that the target took after a prefix it had also taken, as seen by `grow`:
  match      how many tokens before it are the same as at the earlier place (0: no such place)
  rank       of the token that followed there among the drafter's 16 candidates, -1 if it is none of them
  copied     chance of that candidate by the drafter's calibrated odds, 0 if it is none
  first      the same for the drafter's first choice
  first_ok   whether the target took the first choice
  copied_ok  whether it took the token that followed there
Print them in Engine::generate after the walk down the tree, for answers that share no prompt with bench/.
usage: uv run --with numpy python tools/research/copy_odds.py LOG
"""

import sys

import numpy as np


def log_odds(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit(columns: list[np.ndarray], right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Logistic regression by damped steps; returns the weights, constant first, and the fitted chances."""
    x = np.stack([np.ones(len(right)), *columns], 1)
    w = np.zeros(x.shape[1])
    step = 4 / np.linalg.eigvalsh(x.T @ x / len(x))[-1]
    for _ in range(200_000):
        w += step * x.T @ (right - 1 / (1 + np.exp(-x @ w))) / len(right)
    return w, 1 / (1 + np.exp(-x @ w))


def loss(p: np.ndarray, right: np.ndarray) -> float:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-np.where(right, np.log(p), np.log(1 - p)).mean())


def main() -> None:
    match, rank, copied, first, first_ok, copied_ok = np.loadtxt(sys.argv[1]).T
    found, among = match > 0, rank >= 0
    differs = copied < first
    long = np.log(np.maximum(match, 1))
    cases = {
        "REPEATED": (found & among, copied, copied_ok > 0),
        "UNLIKE": (found & among & differs, first, first_ok > 0),
        "UNLIKE_NEW": (found & ~among, first, first_ok > 0),
        "NEW": (found & ~among, None, copied_ok > 0),
    }
    for name, (rows, drafter, right) in cases.items():
        columns = [long[rows]] if drafter is None else [log_odds(drafter[rows]), long[rows]]
        w, p = fit(columns, right[rows])
        before = "" if drafter is None else f", log loss {loss(drafter[rows], right[rows]):.3f} ->"
        print(f"{name:10} {rows.sum():5} cases {w.round(3).tolist()}{before} {loss(p, right[rows]):.3f}")


if __name__ == "__main__":
    main()
