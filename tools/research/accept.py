"""Is the engine as good as the build that people already run? Compares two files of scores, text by text.

usage: accept.py ENGINE.tsv [OTHER.tsv]      OTHER is tests/accept_oq4e.tsv unless given

ENGINE.tsv comes from the references that `cut_accept.py ref FOLDER` writes:
  build/forward2 CHECKPOINT FOLDER/*.bin fast ENGINE.tsv
KL is that of the original weights in float32 against each build, in nats per token of the answers. The 95% interval of
the difference comes from drawing the texts again 20,000 times. Exits with 1 if ENGINE's mean KL is the larger one.
"""

import csv
import sys
from pathlib import Path

import numpy as np


def read(path: str) -> dict[str, dict[str, float]]:
    with Path(path).open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return {r["text"]: {k: float(r[k]) for k in ("rows", "kl", "top1")} for r in rows}


def main() -> None:
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    paths = [sys.argv[1], *(sys.argv[2:] or ["tests/accept_oq4e.tsv"])]
    ours, other = map(read, paths)
    if ours.keys() != other.keys():
        sys.exit(f"other texts: {sorted(ours.keys() ^ other.keys())}")
    names = list(other)
    rows = np.array([other[n]["rows"] for n in names])
    if any(ours[n]["rows"] != other[n]["rows"] for n in names):
        sys.exit("the files score different numbers of rows")
    kl = np.array([[scores[n]["kl"] for n in names] for scores in (ours, other)])
    top1 = np.array([[scores[n]["top1"] for n in names] for scores in (ours, other)])
    for i in np.argsort(kl[1] - kl[0]):
        print(f"{names[i]:14s} {kl[0, i]:.4f}  {kl[1, i]:.4f}  {kl[0, i] - kl[1, i]:+.4f}")
    draw = np.random.default_rng(0).integers(0, len(names), (20000, len(names)))
    weight = rows[draw] / rows[draw].sum(1, keepdims=True)
    low, high = np.quantile((weight * (kl[0] - kl[1])[draw]).sum(1), [0.025, 0.975])
    mean = kl @ rows / rows.sum()
    print(f"\n{len(names)} texts, {rows.sum():.0f} rows")
    for path, k, t in zip(paths, mean, top1.sum(1) / rows.sum(), strict=True):
        print(f"mean KL {k:.5f}, top-1 agreement {100 * t:.2f}%  {path}")
    print(f"difference {mean[0] - mean[1]:+.5f}, 95% interval {low:+.5f} to {high:+.5f}, "
          f"higher KL on {(kl[0] > kl[1]).sum()} texts")  # fmt: skip
    sys.exit(int(mean[0] > mean[1]))


if __name__ == "__main__":
    main()
