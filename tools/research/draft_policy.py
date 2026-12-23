"""Calibrates copied drafts and replays the engine's src/tree.hpp and src/copy.hpp on recorded texts (CPU only).

Data: tables/ from draft_tables.py. Constants are fitted on the "f-" and "tune-" texts; the "h-" and "test-" texts only
report. No text comes from a benchmark prompt.
usage: .venv/bin/python tools/research/draft_policy.py [folder that holds the headers, default src]
"""

import ctypes
import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np
from draft_noise import logistic

OUT = Path.home() / ".cache/ink-metal/research/draft"
FIELDS = ("begin", "row", "prompt", "ids", "tokens", "table", "warm")
SEED = 1234
# Calibration in tree.hpp, for temperatures 0 and 1.
COLD = (0.7575, 0.6536, 3.2779, 1.7674, 2.1442, 1.0637, 0.1959, -0.2193, 0.0174, 0.3003)
WARM = (0.7434, 0.6536, 2.8691, 1.8692, 1.7885, 1.0724, 0.2174, -0.1715, 0.0428, 0.2360)


class Texts(ctypes.Structure):
    _fields_ = [("count", ctypes.c_int), *((k, ctypes.c_void_p) for k in FIELDS)]


class Data:
    def __init__(self):
        files = sorted((OUT / "tables").glob("*.npz"))
        parts = [dict(np.load(f)) for f in files]
        self.names = [f"{f.stem[:-2]}|{f.stem[-1]}" for f in files]
        self.begin = np.concatenate([[0], np.cumsum([len(p["ids"]) for p in parts])]).astype(np.int64)
        self.row = np.concatenate([[0], np.cumsum([len(p["tokens"]) for p in parts])]).astype(np.int64)
        self.prompt = np.array([p["prompt"] for p in parts], np.int32)
        self.ids = np.concatenate([p["ids"] for p in parts]).astype(np.int32)
        self.tokens = np.concatenate([p["tokens"] for p in parts]).astype(np.uint32)
        self.table = np.concatenate([p["table"] for p in parts])
        self.warm = np.array([n.endswith("1") for n in self.names], np.uint8)
        self.texts = Texts(len(files), *(getattr(self, k).ctypes.data for k in FIELDS))

    def text(self, i: int) -> np.ndarray:
        return self.ids[self.begin[i] : self.begin[i + 1]]

    def of(self, kinds: str, warm: int) -> list[int]:
        return [i for i, n in enumerate(self.names) if n.split("-")[0] in kinds.split() and self.warm[i] == warm]


def build(headers: str) -> ctypes.CDLL:
    library = OUT / f"policy-{Path(headers).name}.dylib"
    flags = ["-std=c++20", "-O3", "-Wall", "-Wextra", "-Werror", f"-I{headers}", "-Isrc", "-shared", "-o", str(library)]
    subprocess.run(["clang++", *flags, "tools/research/draft_policy.cpp"], check=True)
    return ctypes.CDLL(str(library))


def replay(d: Data, library: ctypes.CDLL, chain: bool, copy: bool) -> np.ndarray:
    """[texts][tokens, steps, rows, ms, accepted tokens past the drafter's reach]."""
    out = np.zeros((len(d.names), 5))
    library.replay(ctypes.byref(d.texts), int(chain), int(copy), ctypes.c_void_p(out.ctypes.data))
    return out


def copies(d: Data, library: ctypes.CDLL, i: int, behind: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    """For each generated token of text i: the length of the match before it, and what followed that match.

    The `behind` tokens before it count as drafts, which the index does not hold.
    """
    ids, first = d.text(i), int(d.prompt[i]) + behind
    length, token = np.zeros(len(ids) - first, np.int32), np.zeros((len(ids) - first, count), np.int32)
    pointers = [ctypes.c_void_p(x.ctypes.data) for x in (ids, length, token)]
    library.copies(pointers[0], len(ids), first, behind, count, *pointers[1:])
    return length, token


def gumbel(position: int, token: np.ndarray) -> np.ndarray:
    """src/noise.hpp in numpy."""
    x = np.uint32(position * 0x9E3779B1 & 0xFFFFFFFF) ^ (
        token.astype(np.uint32) * np.uint32(0x85EBCA77) + np.uint32(SEED)
    )
    for shift, factor in ((16, 0x85EBCA6B), (13, 0xC2B2AE35)):
        x = (x ^ (x >> np.uint32(shift))) * np.uint32(factor)
    x ^= x >> np.uint32(16)
    return -np.log(-np.log1p(-(x.astype(np.float64) + 0.5) * 2.0**-32 * (1 - 2.0**-24)))


def odds(table: np.ndarray, tokens: np.ndarray, position: int, depth: int, path: float, warm: int):
    """tree.hpp's log-odds of the 16 candidates given the path, and the log-probabilities that add up to the path."""
    c = WARM if warm else COLD
    u = c[0] * table / -16.0 + (c[1] * gumbel(position, tokens) if warm else 0)
    total = np.log(np.exp(u - u.max()).sum())
    inside = c[2] - c[3] * total + c[4] * (depth == 0)
    p = np.minimum(u - u.max() - total - np.log1p(np.exp(-inside)), -1e-4)
    return c[5] * (p - np.log(-np.expm1(p))) + c[6] * path + c[7] * (depth == 0) + c[8] * (depth + 1) + c[9], p


def samples(d: Data, library: ctypes.CDLL, texts: list[int]) -> dict[str, np.ndarray]:
    """Nodes that follow a copy which was right so far.

    Within the drafter's reach, for the match before the anchor: "agree", the copied token is a candidate, [its
    log-odds, log length, right, text]; "other", the best other candidate; "absent", it is not a candidate, [log-odds of
    the best one, ...]. "beyond": after a right block of seven, for the match before the eighth token, [path, ...].
    """
    out: dict[str, list] = {k: [] for k in ("agree", "other", "absent", "beyond")}
    for i in texts:
        ids, first = d.text(i), int(d.prompt[i])
        length, token = copies(d, library, i, 1, 7)
        after, more = copies(d, library, i, 8, 8)
        for a in range(len(ids) - 1 - first):
            rank, path, follows = 0, 0.0, length[a] > 0
            for depth in range(min(7, len(ids) - 1 - first - a)):
                at, table = first + a + 1 + depth, d.table[d.row[i] + a, depth, rank]
                if table.min() == 255:
                    rank = -1
                    break
                among = d.tokens[d.row[i] + a, depth]
                u, p = odds(table, among, at, depth, path, int(d.warm[i]))
                right = np.flatnonzero(among == ids[at])
                if follows:
                    size, same = float(np.log(length[a] + depth)), among == token[a, depth]
                    good = ids[at] == token[a, depth]
                    out["agree" if same.any() else "absent"].append(
                        ((u[same] if same.any() else u).max(), size, good, i)
                    )
                    rest = np.where(same, -99, u)
                    out["other"].append((rest.max(), size, among[rest.argmax()] == ids[at], i))
                    follows = good
                rank = int(right[0]) if len(right) else -1
                if rank < 0:
                    break
                path += p[rank]
            if rank >= 0 and a < len(after) and after[a]:
                for depth in range(min(8, len(ids) - first - a - 8)):
                    good = ids[first + a + 8 + depth] == more[a, depth]
                    out["beyond"].append((path, float(np.log(after[a] + depth)), good, i))
                    if not good:
                        break
    return {k: np.array(v, float) for k, v in out.items()}


def loss(u: np.ndarray, y: np.ndarray) -> float:
    return float(np.logaddexp(0, np.where(y > 0, -u, u)).mean())


def fit(d: Data, library: ctypes.CDLL) -> None:
    for t in (0, 1):
        tune, test = (samples(d, library, d.of(kinds, t)) for kinds in ("f tune", "h test"))
        for kind in tune:
            x, v = (np.column_stack([np.ones(len(s[kind])), s[kind][:, :2]]) for s in (tune, test))
            y, z = tune[kind][:, 2], test[kind][:, 2]
            w = logistic(x, y)
            line = f"T={t} {kind:7s} constant, drafter log-odds (or depth), log length: {np.round(w, 3).tolist()}"
            line += f"  {len(y)}+{len(z)} samples, right {y.mean():.2f} {z.mean():.2f}, test loss {loss(v @ w, z):.3f}"
            print(line, f"(drafter alone {loss(v[:, 1], z):.3f})" if kind in ("agree", "other") else "")
            short = logistic(x[:, ::2], y)
            print(
                f"      without the middle one {np.round(short, 3).tolist()} test loss {loss(v[:, ::2] @ short, z):.3f}"
            )
            p, edges = 1 / (1 + np.exp(-v @ w)), (0, 0.1, 0.3, 0.5, 0.7, 0.85, 0.95, 0.98, 1)
            bins = [(p >= lo) & (p < hi) for lo, hi in itertools.pairwise(edges)]
            print(
                "      test, said > was:", *(f"{p[b].mean():.2f}>{z[b].mean():.2f}({b.sum()})" for b in bins if b.sum())
            )


def report(d: Data, library: ctypes.CDLL) -> None:
    groups = {"short": "f h", "tune": "tune", "test": "test"}
    for t in (0, 1):
        for chain in (True, False):
            for copy in (False, True):
                got, line = (
                    replay(d, library, chain, copy),
                    f"T={t} {'chain' if chain else 'tree '} {'copy' if copy else '    '}",
                )
                for label, kinds in groups.items():
                    x = got[d.of(kinds, t)]
                    tokens, rows, deep = (x[:, k].sum() / x[:, 1].sum() for k in (0, 2, 4))
                    speed = 1000 / (x[:, 3] / x[:, 0]).mean()
                    line += f" | {label} {tokens:.2f} tok ({deep:.2f} deep) {rows:4.1f} rows {speed:5.1f} tok/s"
                print(line)


def main() -> None:
    d, library = Data(), build(sys.argv[1] if len(sys.argv) > 1 else "src")
    print(len(d.names), "texts,", len(d.tokens), "positions")
    fit(d, library)
    report(d, library)


if __name__ == "__main__":
    main()
