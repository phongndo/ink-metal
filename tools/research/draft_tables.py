"""Everything the tree policy can see, at every position of recorded texts: candidates and score tables of the drafter.

Also a second block after a confident first one, two ways: "wide" repeats the block at 16 rows with the seven drafted
tokens given, "gap" anchors a new block at the last drafted token without context for the six before it.
Texts come from ids.json (draft_gen.py) and texts.txt (draft_text.cpp). One npz per text in tables/; scores are stored
as steps of 1/16 below the best of their row, and rows that no policy can reach are left out (255). Resumable.
usage: python3 tools/guard.py --cool 80 --minutes 9 -- ~/.cache/ink-metal/omlx-env/bin/python \\
    tools/research/draft_tables.py
"""

import json
import time

import mlx.core as mx
import numpy as np
from draft_common import CAP, OUT, TAPS, DFlash2, gumbel, target_choice
from draft_tree import run
from probe import load_target

SHARPNESS, REACH, AGAIN, SECONDS = 0.66, 0.01, 0.08, 420
FAR = 140  # steps below the best: shares under 0.003 are not kept


def texts() -> dict[str, tuple[int, list[int]]]:
    old = json.loads((OUT / "ids.json").read_text())
    found = {k: (s["prompt"], s["ids"]) for k, s in old.items() if s["kind"] != "bench"}
    lines = (OUT / "texts.txt").read_text().splitlines()
    return found | {n: (int(p), [int(t) for t in ids]) for n, p, *ids in map(str.split, lines)}


def share(table: np.ndarray, noise: np.ndarray) -> np.ndarray:
    u = SHARPNESS * (table + noise)
    u = np.exp(u - u.max(-1, keepdims=True))
    return u / u.sum(-1, keepdims=True)


def pack(tokens: np.ndarray, table: np.ndarray, reach: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[N, depth, 16, 16] scores to bytes; `reach` [N, depth, 16] is the raw chance of getting to each predecessor.

    Candidates that are far below the best after every such predecessor lose their token, which saves half the space.
    """
    steps = np.round((table.max(-1, keepdims=True) - table) * 16)
    steps = np.where((reach >= REACH)[..., None], np.where(steps > FAR, 254, steps), 255).astype(np.uint8)
    return np.where((steps < 254).any(2), tokens, 0).astype(np.int32), steps


def spread(p: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Chance of reaching each predecessor, [N, depth, 16]: the best path into every candidate."""
    reach = np.zeros(p.shape[:3])
    reach[:, 0, 0] = start  # every rank stands for the anchor there
    for d in range(1, p.shape[1]):
        reach[:, d] = (reach[:, d - 1, :, None] * p[:, d - 1]).max(1)
    return reach


def main() -> None:
    t0, folder = time.time(), OUT / "tables"
    folder.mkdir(exist_ok=True)
    model = load_target()
    drafter, rows = DFlash2(model), 0
    everything = texts()
    for name, (prompt, ids) in everything.items():
        path, warm = folder / f"{name.replace('|', '_')}.npz", name.endswith("1")
        if path.exists() or time.time() - t0 > SECONDS:
            continue
        ids = np.array(ids)
        final, taps, _ = run(model.model, mx.array(ids), tuple(TAPS), ())
        logits = CAP * mx.tanh(model.lm_head(final[prompt - 1 : -1]).astype(mx.float32) / CAP)
        same = float((target_choice(logits, prompt, float(warm)) == mx.array(ids[prompt:])).mean())
        kv = drafter.context(mx.concatenate([taps[t] for t in TAPS], axis=-1), 0)
        at, parts = np.arange(prompt, len(ids) - 1), []

        def draft(anchors, where, count, skip=0, drafter=drafter, kv=kv, warm=warm, **options):
            """Tokens [B, count, 16], score table and noise for the `count` rows after row `skip` of the block."""
            block = drafter.block(mx.array(anchors), mx.array(where), kv, size=skip + count + 1, **options)
            h, logits = (x[:, skip:] for x in block)
            c, raw, z = drafter.candidates(h, logits)
            first = options["known"][:, -1] if skip else mx.array(anchors)
            table = drafter.score_table(first, c, raw, z)
            mx.eval(c, table)
            c, table = np.array(c), np.array(table)
            noise = gumbel(where[:, None, None] + skip + np.arange(1, count + 1)[None, :, None], c)[:, :, None]
            return c, table, noise * warm

        for lo in range(0, len(at), 32):
            where = at[lo : lo + 32]
            c, table, noise = draft(ids[where], where, 7)
            p = share(table, noise)
            reach, n = spread(p, np.ones(len(where))), np.arange(len(where))
            rank, odds, chain = np.zeros(len(where), int), np.ones(len(where)), []
            for d in range(7):
                rank, odds = p[n, d, rank].argmax(-1), odds * p[n, d, rank].max(-1)
                chain.append(c[n, d, rank])
            part = dict(zip(("tokens", "table"), pack(c, table, reach), strict=True))
            sure = np.flatnonzero(odds >= AGAIN)
            chain = np.stack(chain, 1)[sure]
            if len(sure):
                wide = draft(ids[where[sure]], where[sure], 8, 7, known=mx.array(chain))
                gap = draft(chain[:, -1], where[sure] + 7, 7, gap=7)
                for label, (c2, table2, noise2) in (("wide", wide), ("gap", gap)):
                    reach2 = spread(share(table2, noise2), odds[sure])
                    names = (f"{label}_tokens", f"{label}_table")
                    part |= dict(zip(names, pack(c2, table2, reach2), strict=True))
                part |= {"sure": lo + sure, "chain": chain}
            parts.append(part)
        packed = {
            k: np.concatenate([p[k] for p in parts if k in p]) for k in dict.fromkeys(k for p in parts for k in p)
        }
        small = {k: v if v.dtype == np.uint8 else v.astype(np.int32) for k, v in packed.items()}
        np.savez_compressed(path, allow_pickle=False, ids=ids.astype(np.int32), prompt=prompt, **small)
        rows += len(at)
        again = len(packed.get("sure", ()))
        size = path.stat().st_size / 1e6
        print(f"{name} {len(at)} agree {same:.3f} again {again} {size:.2f} MB {time.time() - t0:.0f}s", flush=True)
        mx.clear_cache()
    print(
        f"{len(list(folder.glob('*.npz')))} of {len(everything)} texts, {rows} rows, {time.time() - t0:.0f}s, ", end=""
    )
    print(f"peak {mx.get_peak_memory() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
