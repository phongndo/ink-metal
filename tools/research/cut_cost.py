"""Weight bytes one 8-token verify step reads, and the table of measured cuts.

usage: cut_cost.py     (reads $CUT_DIR/results.jsonl)
"""

import json

import numpy as np
from cut_lib import CORE_LAYERS, EXPERT_PARAMS, HIDDEN, OUT, PROJ_COLS, PROJ_ROWS, SCHEDULE

VISITS = len(SCHEDULE)
HEAD_ROWS = 200058  # the rows after these are padding
CONTROLLER_PARAMS = 4 * (2 * HIDDEN * 64 + 2 * 64 * HIDDEN)
ROUTER_PARAMS = 128 * HIDDEN
Bits = dict[tuple[str, int], float]


def original() -> Bits:
    """Bits per weight of every part, by (part, layer)."""
    out: Bits = {(kind, layer): 16.0 for kind in PROJ_ROWS for layer in range(24)}
    out |= {("experts", layer): 4.5 if layer < 20 else 8.25 for layer in range(24)}
    out |= {("router", layer): 16.0 for layer in range(24)} | {("controllers", layer): 16.0 for layer in CORE_LAYERS}
    return out | {("head", 0): 16.0}


def oq4e() -> Bits:
    bits = original()
    bits |= {(kind, layer): 8.5 for kind in PROJ_ROWS for layer in range(24)}
    return bits | {("experts", layer): 4.5 for layer in range(20, 24)} | {("head", 0): 8.5}


def step_bytes(bits: Bits, reads: list[float], skip_attn: tuple[int, ...] = (), units: float = 1.0) -> dict[str, float]:
    """Bytes by part. `reads` holds the distinct experts of each visit; `units` the share of expert rows kept."""
    total = dict.fromkeys(("attention", "experts", "router and loop", "head"), 0.0)
    for v, count in enumerate(reads):
        layer, loop_pass = SCHEDULE[v]
        if v not in skip_attn:
            total["attention"] += sum(PROJ_ROWS[k] * PROJ_COLS[k] * bits[k, layer] / 8 for k in PROJ_ROWS)
        total["experts"] += count * EXPERT_PARAMS * units * bits["experts", layer] / 8
        total["router and loop"] += ROUTER_PARAMS * bits["router", layer] / 8
        if loop_pass:
            total["router and loop"] += CONTROLLER_PARAMS * bits["controllers", layer] / 8
    total["head"] = HEAD_ROWS * HIDDEN * bits["head", 0] / 8
    return total


def results() -> dict[str, dict]:
    """The latest result of each label."""
    lines = (OUT / "results.jsonl").read_text().splitlines()
    return {f"{r['label']} @{'+'.join(r.get('sets', []))}": r for r in map(json.loads, lines)}


def bpw(name: str) -> float:
    """Bits per weight of a format name such as s4g32 (symmetric), a6g64 (affine) or nvfp4."""
    if name.startswith("nvfp"):
        return int(name[4]) + 0.5
    if name == "int8":
        return 8.0
    bits, group = name[1:].split("g")
    return int(bits) + (32 if name[0] == "a" else 16) / int(group)


def main() -> None:
    table = results()
    base = next(r for k, r in table.items() if k.startswith("original"))
    for name, bits in (("original", original()), ("oQ4e", oq4e())):
        parts = step_bytes(bits, base["reads"])
        print(name, {k: round(v / 1e6) for k, v in parts.items()}, "total", round(sum(parts.values()) / 1e6), "MB")
    for r in table.values():
        print(
            f"{r['label'][:60]:60s} KL {r['kl']:.4f} {r['kl_ci']} p99 {r['p99']:.2f} top1 {100 * r['top1']:.2f} "
            f"ppl {100 * r['ppl']:+.2f}% experts read {np.sum(r['reads']):.0f}"
        )


if __name__ == "__main__":
    main()
