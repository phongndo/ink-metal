"""What would dropping draft rows part of the way through a pass gain? A replay of the odds from tune_verdict.py.

Grows the engine's draft trees from the drafter's calibrated odds, looks again after some visits, and keeps the
rows that still pay for the rest of the pass. Pass times are measured ones. "perfect" keeps exactly the rows that
turn out right.
usage: uv run --with numpy python tools/research/verdict_replay.py FILE.npz [HANDOFF_MS]
"""

import heapq
import sys

import numpy as np

ROWS, PASS = (1, 4, 8, 16), (14.2, 22.4, 30.2, 39.3)  # ms
DRAFT, FIXED, VISITS, DEPTH, MOST = 2.4, 1.5, 48, 7, 16
COST = np.interp(np.arange(MOST + 1), ROWS, PASS)


def grow(branches: np.ndarray, price: float) -> list[tuple[int, int, int, float]]:
    """Rows (parent, depth, candidate, chance) in the order they are taken; row 0 is the anchor."""
    rows, leaves = [(-1, -1, 0, 1.0)], []

    def open_(row: int) -> None:
        _, depth, rank, chance = rows[row]
        if depth + 1 < DEPTH:
            odds = chance * np.exp(branches[depth + 1, rank, :16])
            for c in np.flatnonzero(odds > 0.02):
                heapq.heappush(leaves, (-odds[c], row, depth + 1, int(c)))

    open_(0)
    gain = best = 0.0
    keep = 1
    while leaves and len(rows) < MOST:
        chance, parent, depth, c = heapq.heappop(leaves)
        rows.append((parent, depth, c, -chance))
        gain += -chance - price * (COST[len(rows)] - COST[len(rows) - 1])
        if gain > best:
            best, keep = gain, len(rows)
        open_(len(rows) - 1)
    return rows[:keep]


def replay(data, text: int, pace: float, bold: float, seen: str | None, handoff: float) -> tuple[int, float, int, int]:
    index = data["index"][text]
    done = 0 if seen is None else int(seen.removeprefix("perfect").removeprefix("visit")) + 1
    at = tokens = first = second = 0
    time = 0.0
    while at < len(index):
        i = index[at]
        label, rows = data["label"][i], grow(data["branches"][i], pace * bold)
        on, right = [True], 0  # which rows the target will take
        for parent, depth, c, _ in rows[1:]:
            on.append(on[parent] and label[depth] == c)
        right = sum(on)
        kept = len(rows)
        if seen is None:
            time += DRAFT + COST[kept]
        else:
            if seen.startswith("perfect"):
                keep = set(np.flatnonzero(on))
            else:
                chance = [1.0]
                for parent, depth, c, old in rows[1:]:
                    p = np.exp(data[seen][i, depth, c]) if on[parent] else old / rows[parent][3]
                    chance.append(chance[parent] * p)
                order = sorted(range(len(rows)), key=lambda r: (-chance[r], r))
                left = (VISITS - done) / VISITS
                gain = np.cumsum([chance[r] for r in order]) - pace * left * COST[1 : len(rows) + 1]
                keep = set(order[: int(gain.argmax()) + 1])
            right = sum(o for r, o in enumerate(on) if r in keep)
            loop = done / VISITS * (COST[len(rows)] - FIXED) + (1 - done / VISITS) * (COST[len(keep)] - FIXED)
            time += DRAFT + FIXED + handoff + loop
            kept = len(keep)
        tokens, at, first, second = tokens + right, at + right, first + len(rows), second + kept
    return tokens, time, first, second


def main() -> None:
    raw, handoff = np.load(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
    data = {k: raw[k] for k in raw.files}
    texts = range(int(data["text"].max()) + 1)
    data["index"] = [np.flatnonzero(data["text"] == t) for t in texts]
    texts = [t for t in texts if len(data["index"][t]) > 32]
    sets = {
        "check": [t for t in texts if t < int(data["texts"])],
        "other": [t for t in texts if t >= int(data["texts"])],
    }

    def speed(name: str, bold: float, seen: str | None):
        pace, runs = 0.12, []
        for _ in range(4):
            runs = [replay(data, t, pace, bold, seen, handoff) for t in sets[name]]
            pace = sum(r[0] for r in runs) / sum(r[1] for r in runs)
        rows = [sum(r[k] for r in runs) for k in (2, 3)]
        return np.array([1e3 * r[0] / r[1] for r in runs]), rows[1] / rows[0], sum(r[0] for r in runs)

    tried = (1.0, 0.8, 0.6, 0.45)
    base = {name: {b: speed(name, b, None)[0] for b in (1.2, 1.0, 0.8)} for name in sets}
    use = {}
    for name, other in (("check", "other"), ("other", "check")):
        b = max(base[other], key=lambda k: 1 / np.mean(1 / base[other][k]))
        use[name] = base[name][b]
        print(f"now: {name} {1 / np.mean(1 / use[name]):.1f} tok/s (boldness {b})")
    looks = [k for k in data if k.startswith("visit")]
    for seen in [f"perfect{k.removeprefix('visit')}" for k in looks] + looks:
        found = {name: {b: speed(name, b, seen) for b in tried} for name in sets}
        for name, other in (("check", "other"), ("other", "check")):
            b = max(tried, key=lambda k: 1 / np.mean(1 / found[other][k][0]))  # chosen on the other set
            new, share, _ = found[name][b]
            change = 100 * (new / use[name] - 1)
            print(
                f"{seen:9} {name}: {1 / np.mean(1 / new):6.1f} tok/s, {change.mean():+.1f} +- "
                f"{change.std() / len(change) ** 0.5:.1f}% a text, boldness {b}, {100 * share:.0f}% of the rows kept",
                flush=True,
            )


if __name__ == "__main__":
    main()
