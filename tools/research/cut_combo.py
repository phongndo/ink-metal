"""Combined cuts: applies whole recipes, measures them, and counts the bytes of a verify step.

usage: cut_combo.py FILE.json [SET...]     FILE holds {name: recipe}; sets default to "bench eval long"

A recipe may hold:
  attention  [[layers, projections, format], ...]     later entries win
  corrected  true: attention is rounded with error correction (GPTQ), from this recipe on
  experts    [[layers, format], ...]
  core       [[layers, passes, format], ...]          another copy of these experts for some passes
  head       [format, exact rows]
  narrow     layers whose NVFP4 block scales take 4 bits; it stays on for every later recipe of the file
  route      [[rule, amount, passes or null], ...]    rule: below | window | cap | ranks
  skip_attn, skip_mlp, reuse_mlp, reuse_attn          visits
Formats are names such as s4g32, a6g64, nvfp4 and int8, which has one scale per row (see cut_cost.bpw).
"""

import json
import sys
import time
from pathlib import Path

import cut_edit as cut
from cut_cost import bpw, original, step_bytes
from cut_edit import Edit, Format
from cut_lib import CORE_LAYERS, EXPERT_PARAMS, SCHEDULE, Hooks, Meter, load_sets
from probe import load_target

RULES = {"below": cut.drop_below, "window": cut.drop_window, "cap": cut.cap_window, "ranks": cut.keep_ranks}


def parse(name: str) -> Format:
    if name.startswith("nvfp"):
        return cut.NV4 if name == "nvfp4" else cut.NV3
    if name == "int8":
        return cut.ROW8
    bits, group = name[1:].split("g")
    return {"a": "affine", "s": "symmetric"}[name[0]], int(bits), int(group)


def visits_in(passes: list[int] | None) -> list[int]:
    """Visits of these passes: 0 to 2 are the core's, -1 the prelude and coda."""
    if passes is None:
        return list(range(len(SCHEDULE)))
    return [v for v, (layer, p) in enumerate(SCHEDULE) if (p if layer in CORE_LAYERS else -1) in passes]


def apply(edit: Edit, recipe: dict) -> None:
    if recipe.get("corrected") and not edit.moments:
        edit.correct("qkvo")
    formats: dict[int, dict[str, Format]] = {}
    for layers, kinds, name in recipe.get("attention", []):
        for layer in layers:
            formats.setdefault(layer, {}).update(dict.fromkeys(kinds, parse(name)))
    for layer, chosen in formats.items():
        edit.attention([layer], chosen)
    for layers, name in recipe.get("experts", []):
        edit.experts(layers, parse(name))
    for layers, passes, name in recipe.get("core", []):
        edit.experts_for(layers, passes, parse(name))
    if "narrow" in recipe:
        edit.narrow_scales(recipe["narrow"])
    if "head" in recipe:
        edit.head(parse(recipe["head"][0]), recipe["head"][1])
    if recipe.get("reuse_mlp"):
        cut.reuse_mlp(recipe["reuse_mlp"])
    if recipe.get("reuse_attn"):
        cut.reuse_attention(recipe["reuse_attn"])
    steps = [RULES[rule](amount, visits=visits_in(passes)) for rule, amount, passes in recipe.get("route", [])]
    if steps:
        Hooks.route = cut.chain(*([Hooks.route] if Hooks.route else []), *steps)
    Hooks.skip_attn, Hooks.skip_mlp = set(recipe.get("skip_attn", [])), set(recipe.get("skip_mlp", []))


def cost(recipe: dict, reads: list[float]) -> dict[str, float]:
    bits = original()
    for layers, kinds, name in recipe.get("attention", []):
        bits |= {(kind, layer): bpw(name) for kind in kinds for layer in layers}
    for layers, name in recipe.get("experts", []):
        bits |= {("experts", layer): bpw(name) for layer in layers}
    bits |= {("experts", layer): 4.256 for layer in recipe.get("narrow", [])}
    if "head" in recipe:
        bits["head", 0] = bpw(recipe["head"][0])
    skipped = (*recipe.get("skip_attn", []), *recipe.get("reuse_attn", []))
    total = step_bytes(bits, reads, skipped)
    for layers, passes, name in recipe.get("core", []):
        for v in cut.visits_of(layers, passes):
            total["experts"] -= reads[v] * EXPERT_PARAMS * (bits["experts", SCHEDULE[v][0]] - bpw(name)) / 8
    return total


def main() -> None:
    begin = time.time()
    recipes, sets = json.loads(Path(sys.argv[1]).read_text()), sys.argv[2:] or ["bench", "eval", "long"]
    model = load_target()
    edit = Edit(model)
    edit.cache = True
    meter = Meter(model, load_sets(*sets))
    meter.load_reference()
    for name, recipe in recipes.items():
        apply(edit, recipe)
        r = meter.measure(name, log="combos.jsonl", sets=sets, recipe=recipe)
        parts = cost(recipe, r["reads"])
        print("   MB per step:", {k: round(v / 1e6) for k, v in parts.items()}, round(sum(parts.values()) / 1e6))
        edit.restore()
        if time.time() - begin > 200:
            print("stopped after", name)
            break


if __name__ == "__main__":
    main()
