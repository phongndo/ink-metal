"""Does the target's state part of the way through a pass tell which drafted tokens are right?

A ridge regression from the state after a checked visit to the last state, read by the target's own head, gives odds for
every token. A small calibration then lets the drafter's 16 candidates compete, with "none of them" as one more answer;
its twin that sees only the drafter's scores is the baseline. The regression learns from four of five texts and the
calibration from the fifth, so it knows how far to trust the regression on new text. Saves the odds for further texts,
for verdict_replay.py. No text comes from a benchmark prompt.
usage: python3 tools/guard.py --cool 60 -- ~/.cache/ink-metal/omlx-env/bin/python tools/research/tune_verdict.py \
    EVERY_NTH_TEXT STEPS OUTPUT.npz
"""

import sys
import time
from itertools import pairwise

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from draft_common import TAPS, TOPK, VOCAB, DFlash2
from probe import load_target
from tune_train import load_texts

VISITS, DEPTH, BATCH, HIDDEN = (17, 18, 29), 7, 1024, 2304  # a visit counts from 0; the state is the one after it
RIDGE, HEATS = (1e-3, 3e-3, 1e-2, 3e-2), (0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)


def unit(x) -> mx.array:
    return mx.fast.rms_norm(mx.array(x).astype(mx.float32), None, 1e-6)


def features(scores: mx.array, depth: mx.array) -> tuple[mx.array, mx.array]:
    """Log shares of the candidates [..., 16] and what tells how sure the drafter is."""
    total = mx.logsumexp(scores, axis=-1, keepdims=True)
    share, onehot = scores - total, (depth[..., None] == mx.arange(DEPTH)).astype(mx.float32)
    onehot = mx.broadcast_to(onehot, (*share.shape[:-1], DEPTH))
    top = mx.sort(share, axis=-1)[..., -4:]
    return share, mx.concatenate([total / 10, mx.maximum(top, -8) / 4, onehot], axis=-1)


def start(state: bool) -> dict[str, mx.array]:
    wide = DEPTH + 5 + (3 if state else 0)
    w = {
        "sharp": mx.full((DEPTH,), 0.76),
        "in": mx.random.normal((wide, 32)) / wide**0.5,
        "mid": mx.zeros((32,)),
        "out": mx.zeros((32, 1)),
        "none": mx.zeros((1,)),
    }
    return w | {"trust": mx.full((DEPTH,), 0.1)} if state else w


def judge(w, scores, depth, lens=None, most=None) -> mx.array:
    """Log chances [..., 17] of the candidates and of none of them. `lens`: log odds by the state, `most`: its best."""
    share, f = features(scores, depth)
    logits = share * w["sharp"][depth][..., None]
    if lens is not None and most is not None:
        logits = logits + w["trust"][depth][..., None] * mx.maximum(lens, -20)
        inside, best = mx.logsumexp(lens, axis=-1, keepdims=True), mx.max(lens, axis=-1, keepdims=True)
        f = mx.concatenate([f, mx.maximum(inside, -8) / 4, most[..., None] / 4, (most[..., None] - best) / 4], axis=-1)
    none = mx.tanh(f @ w["in"] + w["mid"]) @ w["out"] + w["none"]
    logits = mx.concatenate([logits, none], axis=-1)
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


class Lens:
    """From the state after a visit to log odds of all tokens."""

    def __init__(self, h: np.ndarray, last: np.ndarray, following: np.ndarray, head: mx.array):
        cut = len(h) * 9 // 10
        xx, xy = mx.zeros((HIDDEN + 1, HIDDEN + 1)), mx.zeros((HIDDEN + 1, HIDDEN))
        for lo in range(0, cut, 4096):
            x = self.inputs(h[lo : min(lo + 4096, cut)])
            xx, xy = xx + x.T @ x, xy + x.T @ mx.array(last[lo : min(lo + 4096, cut)]).astype(mx.float32)
            mx.eval(xx, xy)
        self.head, best = head[:VOCAB].astype(mx.float32), None
        a, b = np.array(xx, np.float64) / cut, np.array(xy, np.float64) / cut
        for ridge in RIDGE:
            self.map = mx.array(np.linalg.solve(a + ridge * np.eye(HIDDEN + 1), b).astype(np.float32))
            for heat in HEATS:
                self.heat = heat
                loss, right = self.test(h[cut:], following[cut:])
                if best is None or loss < best[0]:
                    best = loss, right, ridge, heat, self.map
        assert best is not None
        self.map, self.heat = best[4], best[3]
        self.report = f"lens: log loss {best[0]:.3f}, top-1 {100 * best[1]:.1f}%, ridge {best[2]}, heat {best[3]}"

    @staticmethod
    def inputs(h) -> mx.array:
        x = unit(h)
        return mx.concatenate([x, mx.ones((len(x), 1))], axis=1)

    def odds(self, h) -> mx.array:
        logits = (self.inputs(h) @ self.map) @ self.head.T * self.heat
        return logits - mx.logsumexp(logits, axis=-1, keepdims=True)

    def test(self, h, following, most: int = 4096) -> tuple[float, float]:
        some = np.linspace(0, len(h) - 1, min(most, len(h))).astype(int)
        odds = [self.odds(h[p]) for p in np.array_split(some, 8)]
        true = [mx.array(following[p]) for p in np.array_split(some, 8)]
        loss = [-mx.take_along_axis(o, t[:, None], -1).mean().item() for o, t in zip(odds, true, strict=True)]
        return float(np.mean(loss)), float(
            np.mean([(o.argmax(-1) == t).mean().item() for o, t in zip(odds, true, strict=True)])
        )

    def see(self, h: np.ndarray, rows: np.ndarray, tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Log odds of `tokens` [N, 16] after the states of `rows`, and the highest log odds of any token there."""
        lens, most = np.zeros(tokens.shape, np.float32), np.zeros(len(h), np.float32)
        order = np.argsort(rows, kind="stable")
        ends = np.searchsorted(rows[order], np.arange(0, len(h) + 1024, 1024))
        for at, (lo, hi) in enumerate(pairwise(ends)):
            odds, cases = self.odds(h[at * 1024 : (at + 1) * 1024]), order[lo:hi]
            most[at * 1024 : (at + 1) * 1024] = np.array(odds.max(-1))
            if len(cases):
                lens[cases] = np.array(odds[mx.array(rows[cases] - at * 1024)[:, None], mx.array(tokens[cases])])
        return lens, most[rows]


def collect(model, drafter, texts, full: bool) -> dict[str, np.ndarray]:
    parts: dict[str, list] = {
        k: [] for k in ("h", "tokens", "scores", "row", "label", "table", "text", "at", "last", "next")
    }
    base = 0
    for number, (prompt, ids) in enumerate(texts):
        wanted = sorted({*TAPS, *VISITS})
        out = dict(
            zip(wanted, model.forward(mx.array([ids]), None, capture_layer_ids=wanted).hidden_states, strict=True)
        )
        kv = drafter.context(mx.concatenate([out[t] for t in TAPS], axis=-1)[0], 0)
        h = mx.stack([out[v][0, prompt:].astype(mx.float16) for v in VISITS], axis=1)
        mx.eval(kv, h)
        parts["h"].append(np.array(h))
        parts["last"].append(np.array(out[TAPS[-1]][0, prompt:].astype(mx.float16)))
        parts["next"].append(np.array([*ids[prompt + 1 :], VOCAB]))  # nothing follows the last row
        true, at = np.array(ids), np.arange(prompt, len(ids) - DEPTH - 1)
        for lo in range(0, len(at), 32):
            p = at[lo : lo + 32]
            anchors, n = mx.array(true[p]), np.arange(len(p))
            hidden, logits = drafter.block(anchors, mx.array(p), kv)
            tokens, raw, z = drafter.candidates(hidden, logits)
            table = np.array(drafter.score_table(anchors, tokens, raw, z).astype(mx.float32))
            tokens = np.array(tokens)
            want = true[p[:, None] + 1 + np.arange(DEPTH)]
            same = tokens == want[..., None]
            label = np.where(same.any(-1), same.argmax(-1), TOPK)
            reached = np.cumprod(np.pad(label[:, :-1] < TOPK, ((0, 0), (1, 0)), constant_values=True), 1) > 0
            before = np.pad(label[:, :-1], ((0, 0), (1, 0))) % TOPK
            parts["tokens"].append(tokens.astype(np.int32))
            parts["scores"].append(table[n[:, None], np.arange(DEPTH), before].astype(np.float32))
            parts["row"].append((base + p - prompt)[:, None] + np.arange(DEPTH))
            parts["label"].append(np.where(reached, label, -1))
            if full:
                parts["table"].append(table.astype(np.float16))
                parts["text"].append(np.full(len(p), number))
                parts["at"].append(p - prompt)
        base += len(ids) - prompt
        mx.clear_cache()
    return {k: np.concatenate(v) for k, v in parts.items() if v}


def main() -> None:
    t0, rng = time.time(), np.random.default_rng(5)
    mx.random.seed(5)
    model = load_target()
    train, check, other = load_texts()
    train = train[:: int(sys.argv[1])]
    split = len(train) * 4 // 5
    drafter = DFlash2(model)
    learn = collect(model, drafter, train[:split], False)
    trust = collect(model, drafter, train[split:], False)
    held = collect(model, drafter, check + other, True)
    head = model.lm_head.weight
    model.model.layers = []
    mx.clear_cache()
    n, d = np.nonzero(trust["label"] >= 0)
    m, e = np.nonzero(held["label"] >= 0)
    sizes = f"{len(learn['h'])} rows for the lens, {len(n)} cases for the calibration, {len(m)} to check"
    print(f"{sizes}, {time.time() - t0:.0f}s", flush=True)
    known = learn["next"] < VOCAB
    exact = (unit(learn["last"][:512]) @ head[:VOCAB].astype(mx.float32).T).argmax(-1) == mx.array(learn["next"][:512])
    print(f"the last state itself names {100 * exact.mean().item():.1f}% of the next tokens")

    def loss(w, args, answer):
        return -mx.take_along_axis(judge(w, *args), answer[:, None], -1).mean()

    saved = {k: held[k] for k in ("text", "at", "label", "tokens")} | {"texts": np.array(len(check))}
    step_of = mx.value_and_grad(loss)
    for visit in (None, *range(len(VISITS))):
        w, steps, sets = start(visit is not None), int(sys.argv[2]), []
        lens = (
            None if visit is None else Lens(learn["h"][known, visit], learn["last"][known], learn["next"][known], head)
        )
        for source, i, j in ((trust, n, d), (held, m, e)):
            tokens, seen = source["tokens"][i, j], ()
            if lens is not None:
                seen = lens.see(source["h"][:, visit], source["row"][i, j], tokens)
            sets.append((source["scores"][i, j], j, *seen))
        adam = optim.AdamW(optim.cosine_decay(3e-3, steps), weight_decay=0.01)
        for _ in range(steps):
            pick = rng.integers(0, len(n), BATCH)
            args = tuple(mx.array(a[pick]) for a in sets[0])
            _, grads = step_of(w, args, mx.array(trust["label"][n[pick], d[pick]]))
            w = adam.apply_gradients(grads, w)
            mx.eval(w, adam.state)
        odds = np.full((*held["label"].shape, TOPK + 1), -np.inf, np.float32)
        odds[m, e] = np.concatenate(
            [np.array(judge(w, *(mx.array(a[lo : lo + 8192]) for a in sets[1]))) for lo in range(0, len(m), 8192)]
        )
        label = held["label"][m, e]
        best = odds[m, e].argmax(-1) == label
        text = f"log loss {-odds[m, e, label].mean():.4f}, best guess right {100 * best.mean():.2f}%"
        name = "drafter alone" if visit is None else f"after visit {VISITS[visit]}"
        print(f"{time.time() - t0:5.0f}s {name}: {text}  {lens.report if lens else ''}", flush=True)
        saved["prior" if visit is None else f"visit{VISITS[visit]}"] = odds
        if visit is None:  # for every branch of the tree, also the wrong ones
            depth = mx.arange(DEPTH)[None, :, None]
            every = [
                np.array(judge(w, mx.array(t.astype(np.float32)), mx.broadcast_to(depth, (len(t), DEPTH, TOPK))))
                for t in np.array_split(held["table"], len(held["table"]) // 256 + 1)
            ]
            saved["branches"] = np.concatenate(every).astype(np.float16)
        mx.clear_cache()
    np.savez(sys.argv[3], allow_pickle=False, **saved)
    print(f"peak {mx.get_peak_memory() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
