"""Does a second drafted block pay when the first is very likely right? A replay of chains with measured pass times.

"wide" repeats the block at 16 rows with the seven drafted tokens given; "gap" starts a new block at the last of them,
without states for the six before it. Odds are calibrated, and the confidence that asks for a second block is chosen, on
other texts than those that are reported. No text comes from a benchmark prompt.
usage: python3 tools/guard.py --cool 60 -- ~/.cache/ink-metal/omlx-env/bin/python tools/research/tune_second.py
"""

import mlx.core as mx
import numpy as np
from draft_common import TAPS, DFlash2
from probe import load_target
from tune_train import load_texts

SHARPNESS, FIT_TEXTS, DEPTH = 0.76, 60, 7
ROWS, PASS = (1, 4, 8, 16), (14.2, 22.4, 30.2, 39.3)  # ms
DRAFT, OTHER = 1.9, 0.5


def follow(drafter, anchors, block, skip=0):
    """The best chain [N, 7 or 8] and the drafter's own log-probability of each token given the ones before it."""
    h, logits = (x[:, skip:] for x in block)
    tokens, raw, z = drafter.candidates(h, logits)
    table = drafter.score_table(anchors, tokens, raw, z) * SHARPNESS
    logp = table - mx.logsumexp(table, axis=-1, keepdims=True)
    tokens, logp = np.array(tokens), np.array(logp)
    n, rank, chain, odds = np.arange(len(tokens)), np.zeros(len(tokens), int), [], []
    for d in range(tokens.shape[1]):
        row = logp[n, d, rank]
        rank = row.argmax(-1)
        chain.append(tokens[n, d, rank])
        odds.append(row[n, rank])
    return np.stack(chain, 1), np.cumsum(np.stack(odds, 1), 1)


def monotone(x: np.ndarray, y: np.ndarray):
    """Isotonic regression of outcomes on scores, as a function."""
    order = np.argsort(x)
    blocks: list[list[float]] = []
    for value, right in zip(x[order], y[order].astype(float), strict=True):
        blocks.append([value, right, 1.0])
        while len(blocks) > 1 and blocks[-2][1] / blocks[-2][2] >= blocks[-1][1] / blocks[-1][2]:
            _, right_sum, count = blocks.pop()
            blocks[-1][1] += right_sum
            blocks[-1][2] += count
    at, mean = np.array([b[0] for b in blocks]), np.array([b[1] / b[2] for b in blocks])
    return lambda v: np.interp(v, at, mean)


def replay(text, maps, pace: float, asks: float, kind: str | None) -> tuple[float, float, int]:
    """Tokens, ms and second blocks for one text. `asks`: the chance of a right first block that asks for another."""
    first, right = maps["first"], text["right"]
    at, tokens, time, again = 0, 0.0, 0.0, 0
    while at < len(right):
        odds = [float(first[d](text["odds"][at, d])) for d in range(DEPTH)]
        good, spent = int(right[at]), DRAFT + OTHER
        if kind and odds[-1] >= asks:
            again, spent = again + 1, spent + DRAFT
            odds += [float(m(text["odds"][at, -1] + o)) for m, o in zip(maps[kind], text[kind][at], strict=False)]
            good += int(text[kind + " right"][at]) if good == DEPTH else 0
        gain = 1 + np.cumsum([0.0, *odds]) - pace * np.interp(np.arange(1, len(odds) + 2), ROWS, PASS)
        rows = int(np.argmax(gain))  # drafted tokens in the pass
        step = min(good, rows) + 1
        time += spent + float(np.interp(rows + 1, ROWS, PASS))
        tokens, at = tokens + step, at + step
    return tokens, time, again


def main() -> None:
    model = load_target()
    train, check, other = load_texts()
    sets = {"fit": train[:: len(train) // FIT_TEXTS], "check": check, "other": other}
    drafter, data = DFlash2(model), {}
    for name, texts in sets.items():
        data[name] = []
        for prompt, ids in texts:
            out = model.forward(mx.array([ids]), None, capture_layer_ids=TAPS)
            kv = drafter.context(mx.concatenate(out.hidden_states, axis=-1)[0], 0)
            mx.eval(kv)
            true, at = np.array(ids), np.arange(prompt, len(ids) - 2 * DEPTH - 2)
            parts: dict[str, list] = {k: [] for k in ("odds", "right", "wide", "wide right", "gap", "gap right")}

            def matches(chain, start, true=true):
                return np.cumprod(chain == true[start[:, None] + np.arange(chain.shape[1])], 1).sum(1)

            for lo in range(0, len(at), 32):
                p = at[lo : lo + 32]
                anchors, where = mx.array(true[p]), mx.array(p)
                chain, odds = follow(drafter, anchors, drafter.block(anchors, where, kv))
                last = mx.array(chain[:, -1])
                wide = follow(drafter, last, drafter.block(anchors, where, kv, size=16, known=mx.array(chain)), DEPTH)
                gap = follow(drafter, last, drafter.block(last, where + DEPTH, kv, gap=DEPTH))
                parts["odds"].append(odds)
                parts["right"].append(matches(chain, p + 1))
                for key, (tokens, more) in (("wide", wide), ("gap", gap)):
                    parts[key].append(more)
                    parts[key + " right"].append(matches(tokens, p + 1 + DEPTH))
            if len(at):
                data[name].append({k: np.concatenate(v) for k, v in parts.items()})
            mx.clear_cache()
    joined = {k: np.concatenate([t[k] for t in data["fit"]]) for k in data["fit"][0]}
    full = joined["right"] == DEPTH
    maps = {"first": [monotone(joined["odds"][:, d], joined["right"] > d) for d in range(DEPTH)]}
    for kind in ("wide", "gap"):
        total = joined["odds"][:, -1:] + joined[kind]
        maps[kind] = [monotone(total[:, d], full & (joined[kind + " right"] > d)) for d in range(total.shape[1])]
        print(f"{kind}: after a right first block {joined[kind + ' right'][full].mean():.2f} more tokens are right")
    print(
        f"first block all right: {100 * full.mean():.1f}% of positions; mean accepted {joined['right'].mean() + 1:.2f}"
    )

    def speed(name, asks, kind):
        pace, rates, again = 0.12, [], 0
        for _ in range(4):
            runs = [replay(t, maps, pace, asks, kind) for t in data[name]]
            rates, again = [1e3 * tokens / ms for tokens, ms, _ in runs], sum(r[2] for r in runs)
            pace = sum(r[0] for r in runs) / sum(r[1] for r in runs)
        return np.array(rates), again

    for kind in ("wide", "gap"):
        found = {asks: 1 / np.mean(1 / speed("fit", asks, kind)[0]) for asks in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)}
        asks = max(found, key=lambda a: found[a])
        for name in data:
            (old, _), (new, again) = speed(name, 2, None), speed(name, asks, kind)
            change, before, after = new / old - 1, 1 / np.mean(1 / old), 1 / np.mean(1 / new)
            mean, error = 100 * change.mean(), 100 * change.std() / len(change) ** 0.5
            print(f"{kind:4} asked from {asks}: {name:5} {before:6.1f} -> {after:6.1f} tok/s,", end=" ")
            print(f"{mean:+.1f} +- {error:.1f}% a text, {again} second blocks")


if __name__ == "__main__":
    main()
