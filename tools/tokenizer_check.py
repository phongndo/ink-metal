#!/usr/bin/env python3
"""Compare src/tokenizer.cpp with Hugging Face `tokenizers`, or write the character table that it needs.

usage: ~/.cache/ink-metal/omlx-env/bin/python tools/tokenizer_check.py [--model DIR] [--probe build/probe]
       ~/.cache/ink-metal/omlx-env/bin/python tools/tokenizer_check.py --table > src/unicode.hpp
"""

import argparse
import itertools
import json
import random
import struct
import subprocess
import sys
import time
from pathlib import Path

# This runs in the oMLX environment; the project itself does not depend on `tokenizers`.
from tokenizers import Regex, Tokenizer, pre_tokenizers  # ty: ignore[import-not-found]

ROOT = Path(__file__).resolve().parent.parent
CHARS = "".join(chr(c) for c in range(0x110000) if not 0xD800 <= c < 0xE000)
CLASSES = {"UPPER": r"\p{Lu}\p{Lt}", "LOWER": r"\p{Ll}", "UNCASED": r"\p{Lm}\p{Lo}", "MARK": r"\p{M}"}
CLASSES |= {"NUMBER": r"\p{N}", "SPACE": r"\s"}


def table():
    """The classes as the regex engine inside `tokenizers` knows them, so that both use the same Unicode version."""
    kind = {}
    for name, pattern in CLASSES.items():
        only = pre_tokenizers.Split(Regex(f"[^{pattern}]+"), "removed")
        kind |= dict.fromkeys("".join(s for s, _ in only.pre_tokenize_str(CHARS)), name)
    runs = [(ord(c), k) for c, k in ((c, kind.get(c, "OTHER")) for c in CHARS)]
    runs = [r for i, r in enumerate(runs) if i == 0 or runs[i - 1][1] != r[1]]
    names = ["OTHER", *CLASSES]
    print("// Written by tools/tokenizer_check.py --table; do not edit.\n#pragma once\n#include <cstdint>\n")
    print("namespace unicode {")
    print(f"enum : uint8_t {{ {', '.join(f'{n} = {1 << i}' for i, n in enumerate(names))} }};")
    print("// Runs of characters of one class, as first character << 8 | class. Each ends where the next one starts.")
    print("constexpr uint32_t RUNS[] = {")
    cells = [f"0x{c << 8 | 1 << names.index(k):X}," for c, k in runs]
    line = "   "
    for cell in cells:
        if len(line) + 1 + len(cell) > 120:
            print(line)
            line = "   "
        line += " " + cell
    print(line + "\n};\n} // namespace unicode")


class Probe:
    """Runs build/probe, which reads and writes blocks of bytes with a 32-bit length in front."""

    def __init__(self, path, model):
        self.cmd = [str(path), str(model)]

    def __call__(self, mode, blocks):
        data = b"".join(struct.pack("<I", len(b)) + b for b in blocks)
        out = subprocess.run([*self.cmd, mode], input=data, stdout=subprocess.PIPE, check=True).stdout
        result, i = [], 0
        while i < len(out):
            (n,) = struct.unpack_from("<I", out, i)
            result.append(out[i + 4 : i + 4 + n])
            i += 4 + n
        assert len(result) == len(blocks), f"{len(result)} answers to {len(blocks)} blocks"
        return result


def ids(block):
    return list(struct.unpack(f"<{len(block) // 4}I", block))


def samples(specials, code):
    """Many kinds of text. The same on every run while the repository stays the same."""
    rng = random.Random(1)
    for _ in range(1500):  # code and prose
        i = rng.randrange(len(code))
        yield code[i : i + rng.randrange(1, 600)]
    scripts = [(0x20, 0x7F), (0xA0, 0x250), (0x300, 0x370), (0x370, 0x400), (0x400, 0x530), (0x590, 0x600)]
    scripts += [(0x600, 0x700), (0x900, 0x980), (0xE00, 0xE80), (0x10A0, 0x1100), (0x1E00, 0x2000), (0x2000, 0x2070)]
    scripts += [(0x3040, 0x3100), (0x4E00, 0x9FFF), (0xAC00, 0xD7A4), (0x1F300, 0x1FAFF), (0x10400, 0x10450)]
    for low, high in scripts:  # one script with spaces, digits and marks
        for _ in range(70):
            pool = [chr(rng.randrange(low, high)) for _ in range(12)] + [" ", " ", "1", "\n", "'", "\u0301"]
            yield "".join(rng.choices(pool, k=rng.randrange(1, 80)))
    for _ in range(600):  # any characters at all
        yield "".join(rng.choices(CHARS, k=rng.randrange(1, 60)))
    # What the pattern treats specially: every combination of up to four of these, then longer random ones.
    parts = ["a", "B", "\u01c5", "\u02b0", "\u4e2d", "\u0301", "7", " ", "\t", "\n", "\r", "/", ".", "\u00a0", "'s"]
    for n in range(1, 4):
        yield from map("".join, itertools.product(parts, repeat=n))
    parts += ["'S", "'\u017f", "'re", "'LL", "'ve", "'l", "'", "\u2028", "\x00", "\u00b2", "\u0660", "\U0001f600", "  "]
    for _ in range(4000):
        yield "".join(rng.choices(parts, k=rng.randrange(4, 30)))
    for base in ("don", "DON", "\u4e2d", "x\u0301", "9", " ", "."):  # contractions in every case and with other letters
        for end in ("'S", "'T", "'Re", "'vE", "'M", "'Ll", "'D", "'\u017f", "'\u212a", "'x", "'r", "'l", "'\ufb01"):
            yield base + end + rng.choice(["", " ", "n", "\n"])
    zwj = ["\U0001f468\u200d\U0001f469\u200d\U0001f467", "\U0001f1f5\U0001f1f9", "\U0001f44d\U0001f3fd", "\u2764\ufe0f"]
    for _ in range(300):  # emoji sequences
        yield "".join(rng.choices([*zwj, " ", "ok", "!"], k=rng.randrange(1, 20)))
    for c in (
        " ",
        "\n",
        "\t",
        "\r\n",
        " \n",
        "a",
        "A",
        "ab",
        "=",
        "-",
        "0",
        "\u4e2d",
        "\u0301",
        "\U0001f600",
        "/",
        "\n/",
    ):
        for n in (1, 2, 3, 7, 16, 45, 46, 47, 80, 127, 128, 129, 1000, 5000):  # runs
            yield c * n
            yield "x" + c * n + "y"
    for _ in range(400):  # special tokens, whole and broken
        names = [*specials, "<|", "|>", "<|end_message|", "<|unused_7|>", "<", "<|<|"]
        yield "".join(rng.choices([*names, " ", "hi", "\n", "<|message_user|>"], k=rng.randrange(1, 12)))


def invalid():
    rng = random.Random(2)
    yield from (bytes([b]) for b in range(128, 256))
    for lead in range(0xC0, 0x100):
        for second in (0x00, 0x7F, 0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF, 0xC0):
            yield bytes([lead, second])
            yield bytes([0x61, lead, second, 0x80, 0x80, 0x62])
    good = "h\u00e9llo \u4e2d\u6587 \U0001f600 ok".encode()
    for _ in range(1000):
        b = bytearray(good * rng.randrange(1, 4))
        for _ in range(rng.randrange(1, 6)):
            b[rng.randrange(len(b))] = rng.randrange(256)
        yield bytes(b[: rng.randrange(1, len(b) + 1)])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, default=Path.home() / ".cache/ink-metal/target")
    p.add_argument("--probe", type=Path, default=ROOT / "build/probe")
    p.add_argument("--table", action="store_true", help="print src/unicode.hpp")
    a = p.parse_args()
    if a.table:
        return table()

    spec = json.loads((a.model / "tokenizer.json").read_text())
    probe, vocab = Probe(a.probe, a.model), spec["model"]["vocab"]
    plain = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    plain.encode_special_tokens = True  # the text of a special token is ordinary text
    whole = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    failed = 0

    def report(name, cases, got, want):
        nonlocal failed
        bad = [(c, g, w) for c, g, w in zip(cases, got, want, strict=True) if g != w]
        failed += len(bad)
        print(f"{name:44s} {len(cases) - len(bad):6d} of {len(cases)} equal")
        for c, g, w in sorted(bad, key=lambda x: len(x[0]))[:3]:
            print(f"  {c!r:.200}\n    ours      {g!r:.300}\n    reference {w!r:.300}")

    cuts = ((w, w[:i], w[i:]) for w in vocab for i in range(1, len(w)))
    splits = [(vocab[w], vocab[x], vocab[y]) for w, x, y in cuts if x in vocab and y in vocab]
    merges = [(vocab[x + y], vocab[x], vocab[y]) for x, y in spec["model"]["merges"]]
    report("merges follow from the vocabulary", ["merges"], [sorted(splits)], [merges])

    files = [p for d in ("src", "tools", "bench", "tests", "third_party") for p in sorted((ROOT / d).rglob("*"))]
    code = "\n".join(p.read_text(errors="replace") for p in files if p.is_file() and p.suffix != ".pyc")
    texts = list(dict.fromkeys(samples([t["content"] for t in spec["added_tokens"]], code)))
    raw = [t.encode() for t in texts]
    ours = [ids(b) for b in probe("encode", raw)]
    report("encode, special tokens as text", texts, ours, [e.ids for e in plain.encode_batch(texts, False)])
    special = min(t["id"] for t in spec["added_tokens"])
    report("no special token from any text", texts, [max(x) >= special for x in ours], [False] * len(texts))
    full = [e.ids for e in whole.encode_batch(texts, False)]
    report("encode a prompt with special tokens", texts, [ids(b) for b in probe("prompt", raw)], full)

    broken = list(invalid())
    want = [e.ids for e in plain.encode_batch([b.decode(errors="replace") for b in broken], False)]
    report("encode invalid UTF-8", broken, [ids(b) for b in probe("encode", broken)], want)

    # Random tokens make invalid UTF-8 most of the time. The probe feeds one token at a time and joins the pieces.
    rng = random.Random(3)
    lists = [*full, *([rng.randrange(special) for _ in range(rng.randrange(1, 40))] for _ in range(3000))]
    got = [b.decode() for b in probe("decode", [struct.pack(f"<{len(x)}I", *x) for x in lists])]
    report("streaming decode", lists, got, whole.decode_batch(lists, skip_special_tokens=False))

    # The worst case for a merge loop is one very long word.
    for name, text in {"code": code, "mixed samples": "".join(texts), "one long word": "ab" * 500_000}.items():
        t0 = time.perf_counter()
        plain.encode(text)
        mb = len(text.encode()) / 1e6
        rate = mb / (time.perf_counter() - t0)
        print(f"{mb:.1f} MB of {name}: {probe('speed', [text.encode()])[0].decode()}; tokenizers {rate:.1f} MB/s")
    return failed > 0


if __name__ == "__main__":
    sys.exit(main())
