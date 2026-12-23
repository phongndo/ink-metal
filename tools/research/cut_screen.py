"""Measures cuts one at a time. Each group loads the original model once and edits it in place.

usage: cut_screen.py GROUP[,GROUP...] [SET...]     sets default to "bench eval"
Results are appended to $CUT_DIR/results.jsonl; a label already there is not measured again.
"""

import json
import sys
import time
import traceback
from collections.abc import Iterable, Iterator

import cut_edit as cut
import mlx.core as mx
from cut_edit import A3, A4, A5, A6, A8, KINDS, NV3, NV4, ROW8, S3, S4, S5, S6, S8, Edit, visits_of
from cut_lib import CORE_LAYERS, OUT, SCHEDULE, Hooks, Meter, Pace, load_sets
from probe import load_target

LIMIT_S = 200.0  # then the next job gets the GPU
ALL, LAST = range(24), range(20, 24)
PRELUDE, CODA = range(6), range(18, 24)
NAMES = {A8: "a8g64", A6: "a6g64", A5: "a5g64", A4: "a4g64", A3: "a3g64", NV4: "nvfp4"} | {
    S8: "s8g32",
    S6: "s6g32",
    S5: "s5g32",
    S4: "s4g32",
    S3: "s3g32",
    ROW8: "int8 per row",
    NV3: "nvfp3",
}


def attention(edit: Edit) -> Iterator[str]:
    """All attention projections of all layers in one format, rounded without correction."""
    for fmt in (A8, ROW8, S8, S4, A4, A6, ("affine", 4, 32)):
        edit.attention(ALL, dict.fromkeys(KINDS, fmt))
        yield f"attn all {NAMES.get(fmt, 'a4g32')}"


def attention_mix(edit: Edit) -> Iterator[str]:
    """One scale per row at 8 bits, and 4 bits for one of the three large matrices with the rest at 8."""
    edit.correct("qkvo")
    edit.cache = True
    edit.attention(ALL, dict.fromkeys(KINDS, ROW8))
    yield "attn all int8 per row corrected"
    for kind in ("gate", "q", "o"):
        edit.attention(ALL, dict.fromkeys(KINDS, A8) | {kind: S4})
        yield f"attn a8g64, {kind} s4g32 corrected"
    for kind in ("gate", "q", "o"):
        for name, layers in (("prelude", PRELUDE), ("core", CORE_LAYERS), ("coda", CODA)):
            edit.attention(ALL, dict.fromkeys(KINDS, A8))
            edit.attention(layers, {k: S4 if k == kind else A8 for k in KINDS})
            yield f"attn a8g64, {kind} s4g32 in {name} corrected"


def attention_plain(edit: Edit) -> Iterator[str]:
    """What the search and the input weighting are worth."""
    edit.attention(ALL, dict.fromkeys(KINDS, S4), weighted=False)
    yield "attn all s4g32 unweighted"
    edit.attention(ALL, dict.fromkeys(KINDS, A8), weighted=False, search=False)
    yield "attn all a8g64 plain"


def attention_kinds(edit: Edit) -> Iterator[str]:
    """Which projection, and which part of the network, tolerates 4 bits."""
    for kind in KINDS:
        edit.attention(ALL, {kind: S4})
        yield f"attn {kind} s4g32"
    for name, layers in (("prelude", PRELUDE), ("core", CORE_LAYERS), ("coda", CODA)):
        edit.attention(layers, dict.fromkeys(KINDS, S4))
        yield f"attn {name} s4g32"
    for name, layers in (("full layers", (5, 11, 17, 23)),):
        edit.attention(layers, dict.fromkeys(KINDS, S4))
        yield f"attn {name} s4g32"


def attention_layers(edit: Edit) -> Iterator[str]:
    for layer in ALL:
        edit.attention([layer], dict.fromkeys(KINDS, S4))
        yield f"attn layer {layer} s4g32"


def head(edit: Edit) -> Iterator[str]:
    for fmt in (A8, S8, A6, S6, S4, A4, S3):
        edit.head(fmt)
        yield f"head {NAMES[fmt]}"
    two: cut.Format = ("affine", 2, 64)
    for fmt, count in ((S4, 32), (S4, 128), (S3, 32), (S3, 128), (two, 128), (two, 512)):
        edit.head(fmt, rerank=count)
        yield f"head {NAMES.get(fmt, 'a2g64')} + {count} exact rows"


def last_experts(edit: Edit) -> Iterator[str]:
    """Layers 20-23, MXFP8 in the checkpoint."""
    for fmt in (NV4, S4, A4, ("affine", 4, 32), S3):
        edit.experts(LAST, fmt)
        yield f"experts 20-23 {NAMES.get(fmt, 'a4g32')}"
    edit.experts(LAST, NV4, weighted=False)
    yield "experts 20-23 nvfp4 unweighted"
    for layer in LAST:
        edit.experts([layer], NV4)
        yield f"experts {layer} nvfp4"


def drop(edit: Edit) -> Iterator[str]:
    """Routes left out by their weight."""
    for share in (0.02, 0.04, 0.06, 0.08):
        for renormalise in (True, False):
            Hooks.route = cut.drop_below(share, renormalise)
            yield f"routes under {share}{'' if renormalise else ' not renormalised'}"
    for count in (7, 6, 5):
        Hooks.route = cut.keep_ranks(count, renormalise=True)
        yield f"top {count} routes"
    for share in (0.04, 0.08, 0.12, 0.16):
        Hooks.route = cut.drop_window(share, renormalise=True)
        yield f"window sum under {share}"
    for count in (24, 20, 16):
        Hooks.route = cut.cap_window(count, renormalise=True)
        yield f"window cap {count}"


def window(edit: Edit) -> Iterator[str]:
    """Experts left out for a whole window, without renormalising (which does more harm than good)."""
    sizes = cut.output_sizes(edit.stats, edit.model)
    for share in (0.06, 0.08, 0.1, 0.12):
        Hooks.route = cut.drop_window(share, renormalise=False)
        yield f"window sum under {share} not renormalised"
        Hooks.route = cut.drop_window(share, renormalise=False, scale=sizes)
        yield f"window sum times output size under {share} not renormalised"
    groups = {"prelude and coda": visits_of((*PRELUDE, *CODA))}
    groups |= {f"pass {p + 1}": visits_of(CORE_LAYERS, [p]) for p in range(3)}
    for name, visits in groups.items():
        Hooks.route = cut.drop_window(0.12, renormalise=False, visits=visits)
        yield f"window sum under 0.12 not renormalised, {name}"
    Hooks.route = cut.cap_window(24, renormalise=False)
    yield "window cap 24 not renormalised"


def window_fill(edit: Edit) -> Iterator[str]:
    """What a skipped expert is judged by, and what answers in its place."""
    sizes, means = cut.output_sizes(edit.stats, edit.model), cut.output_means(edit.model)
    for share in (0.06, 0.08, 0.1):
        Hooks.route = cut.drop_window(share, False, squared=True)
        yield f"window rms under {share} not renormalised"
        Hooks.route = cut.drop_window(share, False, squared=True, scale=sizes)
        yield f"window rms times output size under {share} not renormalised"
    for share in (0.08, 0.1, 0.12):
        Hooks.route = cut.drop_window(share, False, means=means)
        yield f"window sum under {share}, average output instead"
    Hooks.route = cut.drop_window(0.1, False, squared=True, scale=sizes, means=means)
    yield "window rms times output size under 0.1, average output instead"


def drop_by_pass(edit: Edit) -> Iterator[str]:
    """The cut-off on a token's route weight, in one part of the network at a time."""
    parts = {f"pass {p + 1}": visits_of(CORE_LAYERS, [p]) for p in (2, 1, 0)}
    parts |= {"prelude": visits_of(PRELUDE), "coda": visits_of(CODA)}
    for share in (0.06, 0.08):
        for name, visits in parts.items():
            Hooks.route = cut.drop_below(share, renormalise=False, visits=visits)
            yield f"routes under {share} not renormalised, {name}"


def swap(_: Edit) -> Iterator[str]:
    """Rows of a window share experts by swapping near ties. Margin 0 only checks the hook."""
    for margin in (0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12):
        Hooks.choose = cut.swap_window(margin)
        yield f"window swap within {margin}"


def skip(kind: str, visits: Iterable[int]) -> Iterator[str]:
    """Leaves out the attention or the experts of one visit."""
    for v in visits:
        (Hooks.skip_mlp if kind == "mlp" else Hooks.skip_attn).add(v)
        yield f"skip {kind} of visit {v} (layer {SCHEDULE[v][0]}, pass {SCHEDULE[v][1] + 1})"


def dead(_: Edit) -> Iterator[str]:
    """Every visit without its attention, and the later ones without their experts; the likeliest first."""
    Pace.ratio = 1.0  # one pause of the guard costs more than all these rests
    yield from skip("mlp", range(32, 42))
    yield from skip("attn", (*range(30, 42), *range(18, 30), *range(6, 18)))
    yield from skip("mlp", range(42, 48))
    yield from skip("attn", (*range(42, 48), *range(6)))


def reuse(edit: Edit) -> Iterator[str]:
    """Later passes answer with the previous pass's output."""
    third, second = visits_of(CORE_LAYERS, [2]), visits_of(CORE_LAYERS, [1])
    for v in third:
        cut.reuse_mlp([v])
        yield f"reuse mlp at visit {v} (layer {SCHEDULE[v][0]}, pass 3)"
    for name, visits in (("pass 3", third), ("pass 2", second)):
        cut.reuse_mlp(visits)
        yield f"reuse mlp, all of {name}"
        cut.reuse_attention(visits)
        yield f"reuse attention, all of {name}"
    for limit in (0.1, 0.2, 0.3):
        cut.reuse_mlp(third, limit)
        yield f"reuse mlp in pass 3 where the input moved under {limit}"


def passes(edit: Edit) -> Iterator[str]:
    """Whole passes left out."""
    inner = edit.model.model
    for count in (2, 1):
        edit._set(inner, "_schedule", tuple(s for s in SCHEDULE if s[1] < count))
        yield f"{count} passes"


def core_plain(edit: Edit, fmt: cut.Format) -> Iterator[str]:
    """The core experts at 3 bits without correction: in every pass, one pass, or some layers. One pass only means
    another copy in RAM, not more bytes per step."""
    stacks = {layer: edit.requantized(layer, fmt) for layer in CORE_LAYERS}
    where = {"all passes": visits_of(CORE_LAYERS)}
    where |= {f"pass {p + 1}": visits_of(CORE_LAYERS, [p]) for p in (2, 1, 0)}
    where |= {f"layers {a}-{a + 2}": visits_of(range(a, a + 3)) for a in (6, 9, 12, 15)}
    for name, visits in where.items():
        Hooks.experts = {v: stacks[SCHEDULE[v][0]] for v in visits}
        yield f"core experts {NAMES[fmt]}, {name}"


def thin_rest(edit: Edit) -> Iterator[str]:
    edit.experts(PRELUDE, A3)
    yield "prelude experts a3g64"
    edit.experts((18, 19), A3)
    yield "experts 18-19 a3g64"
    edit.experts(LAST, A3)
    yield "experts 20-23 a3g64"


def units(edit: Edit) -> Iterator[str]:
    """Hidden units of each expert that carry the least output power."""
    for share in (0.0625, 0.125, 0.25):
        edit.close_units(ALL, share)
        yield f"drop {share:.4g} of the units"


def corrected_attention(edit: Edit) -> Iterator[str]:
    """Attention with error-correcting rounding (GPTQ)."""
    edit.correct("qkvo")
    for fmt in (S4, NV4, A4, S5, A5, A6, S3):
        edit.attention(ALL, dict.fromkeys(KINDS, fmt))
        yield f"attn all {NAMES[fmt]} corrected"
    for name, layers in (("prelude", PRELUDE), ("core", CORE_LAYERS), ("coda", CODA)):
        edit.attention(layers, dict.fromkeys(KINDS, S4))
        yield f"attn {name} s4g32 corrected"
    for kind in KINDS:
        edit.attention(ALL, {kind: S4})
        yield f"attn {kind} s4g32 corrected"


def corrected_experts(edit: Edit) -> Iterator[str]:
    """Experts with error-correcting rounding of w13."""
    edit.correct(["mlp"])
    for fmt in (NV4, S4, A4, A3):
        edit.experts(LAST, fmt)
        yield f"experts 20-23 {NAMES[fmt]} corrected"
    edit.experts(CORE_LAYERS, A3)
    yield "core experts a3g64 corrected"


def jitter(edit: Edit) -> Iterator[str]:
    """Attention weights off by a random relative error. Shows the floor below which rounding alone decides."""
    for size in (1e-4, 4e-3, 6.4e-2):
        for layer in ALL:
            attn = edit.model.model.layers[layer].attn
            for name in ("in_proj", "q_proj", "k_proj", "v_proj", "o_proj"):
                if name in attn:
                    w = attn[name].weight
                    w = w * (1 + size * mx.random.normal(w.shape))
                    mx.eval(w)
                    edit._set(attn[name], "weight", w)
        yield f"attention weights times 1 + {size} * noise"


def scales(edit: Edit) -> Iterator[str]:
    """NVFP4 block scales in 4 bits instead of 8. Last in its process: the originals are gone."""
    print("blocks changed:", edit.narrow_scales(range(20)))
    yield "4-bit block scales, experts 0-19"


GROUPS = {
    "scales": scales,
    "jitter": jitter,
    "corrected_attention": corrected_attention,
    "corrected_experts": corrected_experts,
    "skip_mlp": lambda _: skip("mlp", range(48)),
    "dead": dead,
    "swap": swap,
    "reuse": reuse,
    "passes": passes,
    "core_nvfp3": lambda edit: core_plain(edit, NV3),
    "core_s3": lambda edit: core_plain(edit, S3),
    "thin_rest": thin_rest,
    "units": units,
    "attention": attention,
    "attention_plain": attention_plain,
    "attention_mix": attention_mix,
    "attention_kinds": attention_kinds,
    "attention_layers": attention_layers,
    "head": head,
    "last_experts": last_experts,
    "drop": drop,
    "drop_by_pass": drop_by_pass,
    "window": window,
    "window_fill": window_fill,
}


def main() -> None:
    begin = time.time()
    groups, sets = sys.argv[1].split(","), sys.argv[2:] or ["bench", "eval"]
    log = OUT / "results.jsonl"
    done = {(r["label"], *r.get("sets", [])) for r in map(json.loads, log.read_text().splitlines())}
    model = load_target()
    meter, edit = Meter(model, load_sets(*sets)), Edit(model)
    meter.load_reference()
    print(f"loaded in {time.time() - begin:.0f}s, {groups} on {sets}", flush=True)
    for group in groups:
        try:
            for label in GROUPS[group](edit):
                if (label, *sets) not in done:
                    meter.measure(label, group=group, sets=sets)
                edit.restore()
                if time.time() - begin > LIMIT_S:
                    print(f"stopped in {group} after {label}: run again to go on")
                    return
        except (ValueError, RuntimeError, TypeError, KeyError):
            traceback.print_exc()
            edit.restore()
    print(f"total {time.time() - begin:.0f}s")


if __name__ == "__main__":
    main()
