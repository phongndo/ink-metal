"""Experts, draft scores and exit-probe scores for a wide draft tree at every position of every stream.

For each anchor the tree holds the likeliest nodes under the calibrated drafter: every node on the target's true path
that the search meets, plus OFF nodes off it. One target pass scores the stream and all its trees (draft_tree.py), so
any smaller tree can be replayed offline with its true expert sets. Only small integers and scores are saved.

usage: python3 tools/guard.py --cool 40 -- ~/.cache/ink-metal/omlx-env/bin/python tools/research/draft_collect.py
"""

import heapq
import json
import time

import mlx.core as mx
import numpy as np
from draft_calib import log_prob
from draft_common import BLOCK, OUT, TAPS, DFlash2, gumbel
from draft_tree import EXITS, Tree, run
from probe import RouteLog, load_target

OFF, POSITIONS = 22, 160


def grow(lp: np.ndarray, tokens: np.ndarray, truth: np.ndarray, off: int, chain_first: bool = True):
    """The best chain if asked, then best-first nodes, from calibrated scores lp [7, 16 predecessors, 16].

    Nodes: (parent, depth, column, on path)."""
    nodes, heap, outside, chain = [], [], 0, {-1} if chain_first else set()

    def push(parent, depth, column, base, on):
        for rank, c in enumerate(np.argsort(-lp[depth, column])[:8]):
            first = 0 if rank == 0 and parent in chain else 1
            heapq.heappush(heap, (first, -(base + lp[depth, column, c]), parent, depth, int(c), on))

    push(-1, 0, 0, 0.0, True)
    while outside < off:
        first, value, parent, depth, c, parent_on = heapq.heappop(heap)
        on = parent_on and tokens[depth, c] == truth[depth]
        nodes.append((parent, depth, c, on))
        outside += not on
        if first == 0:
            chain.add(len(nodes) - 1)
        if depth + 1 < BLOCK - 1:
            push(len(nodes) - 1, depth + 1, c, -value, on)
    return nodes


def scores_for(drafter, taps, ids, at):
    """Candidates [P, 7, 16] and scores [P, 7, 16 predecessors, 16] for the anchors `at`."""
    kv, tokens, tables = drafter.context(taps, 0), [], []
    for lo in range(0, len(at), 48):
        part = at[lo : lo + 48]
        anchors = mx.array(ids[part])
        c, raw, z = drafter.candidates(*drafter.block(anchors, mx.array(part), kv))
        table = drafter.score_table(anchors, c, raw, z)
        mx.eval(c, table)
        tokens.append(np.array(c))
        tables.append(np.array(table))
    return np.concatenate(tokens), np.concatenate(tables)


def plant(inner, drafter: DFlash2, ids: np.ndarray, first: int, warm: bool, weights: dict, off: int = OFF) -> dict:
    """Drafts and wide trees for every anchor of a stream.

    Row numbers: the stream, then `off` rows per anchor. On-path nodes are stream rows.
    """
    at = np.arange(first, min(first + POSITIONS, len(ids) - BLOCK + 1))
    _, taps, _ = run(inner, mx.array(ids), tuple(TAPS))
    tokens, table = scores_for(drafter, mx.concatenate([taps[t] for t in TAPS], axis=-1), ids, at)
    noise = gumbel(at[:, None, None] + np.arange(1, BLOCK)[None, :, None], tokens)[:, :, None]
    noise = np.broadcast_to(noise if warm else np.zeros_like(noise), table.shape)
    depth = np.arange(1, BLOCK)[None, :, None]
    draft = log_prob(weights["draft"], table, None, noise, depth)
    blind = log_prob(weights["mode"], table, None, np.zeros_like(noise), depth)
    reached = np.full((len(at), BLOCK - 1), 99)  # size of the noise-blind tree when it meets each true token
    t, parents, extra, flat = len(ids), np.zeros((len(at), off), int), np.zeros((len(at), off), ids.dtype), []
    for p, a in enumerate(at):
        truth = ids[a + 1 : a + BLOCK]
        for size, (_, d, _, on) in enumerate(grow(blind[p], tokens[p], truth, off, False)):
            if on:
                reached[p, d] = size + 1
        nodes, rows, outside = grow(draft[p], tokens[p], truth, off), [], 0
        for parent, d, c, on in nodes:
            up = a if parent < 0 else rows[parent]
            if on:
                rows.append(a + 1 + d)
            else:
                parents[p, outside], extra[p, outside] = up, tokens[p, d, c]
                rows.append(t + p * off + outside)
                outside += 1
            flat.append((p, parent, d, c, on, rows[-1], up, nodes[parent][2] if parent >= 0 else 0))
    assert t + parents.size < 8192
    names = ("position", "parent", "depth", "candidate", "on", "row", "up", "column")
    out = dict(zip(names, np.array(flat).T, strict=True))
    out |= {"at": at, "tokens": tokens, "table": table, "noise": noise, "draft": draft, "reached": reached}
    return out | {"parents": parents, "rows": np.concatenate([ids, extra.ravel()])}


def main() -> None:
    t0 = time.time()
    folder = OUT / "tree"
    folder.mkdir(exist_ok=True)
    streams = json.loads((OUT / "ids.json").read_text())
    calib = json.loads((OUT / "calib.json").read_text())
    probe = np.load(OUT / "lens.npz")
    log, model = RouteLog(), load_target()
    inner, head, drafter = model.model, model.lm_head.weight.astype(mx.float32), DFlash2(model)
    maps = {v: [mx.array(probe[f"{s}{v}"].astype(np.float32)) for s in ("left", "right")] for v in EXITS}
    maps = {v: (left[:, :128], right[:128]) for v, (left, right) in maps.items()}
    for name, stream in streams.items():
        path = folder / f"{name.replace('|', '_')}.npz"
        if stream["kind"] == "fit" or path.exists() or time.time() - t0 > 300:
            continue
        ids, w = np.array(stream["ids"]), calib["1" if name.endswith("|1") else "0"]
        tree = plant(inner, drafter, ids, stream["prompt"], name.endswith("|1"), w)
        log.on = True
        with Tree(len(ids), tree["parents"]):
            _, _, states = run(inner, mx.array(tree["rows"]))
        log.on = False
        experts = np.sort(np.stack([np.array(e) for e, _ in log.rows]), axis=-1).astype(np.uint8)  # [48, rows, 8]
        log.rows = []
        p, d, c, up, column = (tree[k] for k in ("position", "depth", "candidate", "up", "column"))
        lp = [tree["draft"][p, d, column, c]]
        for v in EXITS:
            x, parts = (states[v] @ maps[v][0]) @ maps[v][1], []
            for lo in range(0, len(p), 1024):
                s = slice(lo, lo + 1024)
                columns = head[mx.array(tree["tokens"][p[s], d[s]])]
                parts.append(np.array((columns @ x[mx.array(up[s])][..., None])[..., 0]))
            scores, noise = tree["table"][p, d, column], tree["noise"][p, d, column]
            fused = log_prob(w[str(v)], scores, np.concatenate(parts), noise, d + 1)
            lp.append(np.take_along_axis(fused, c[:, None], -1)[:, 0])
        np.savez_compressed(
            path,
            allow_pickle=False,
            at=tree["at"],
            reached=tree["reached"].astype(np.int8),
            position=p.astype(np.int16),
            parent=tree["parent"].astype(np.int16),
            depth=(d + 1).astype(np.int8),
            on=tree["on"].astype(bool),
            row=tree["row"].astype(np.int32),
            token=tree["tokens"][p, d, c].astype(np.int32),
            lp=np.stack(lp, 1).astype(np.float16),
            experts=np.diff(experts, axis=-1, prepend=0).astype(np.uint8).transpose(2, 0, 1),
        )
        print(name, len(tree["at"]), len(p), f"{path.stat().st_size / 1e6:.2f} MB {time.time() - t0:.0f}s", flush=True)
        mx.clear_cache()
    print(len(list(folder.glob("*.npz"))), "files", f"peak {mx.get_peak_memory() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
