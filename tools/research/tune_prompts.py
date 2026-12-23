"""Prompts to fine-tune the drafter with, written by the model itself (CPU only).

usage: tune_prompts.py ask       asks.json: requests for lists of prompts, for draft_text.cpp to answer
       tune_prompts.py collect   tune.json: the prompts in those answers, and questions about standard library code
Prompts that share a run of five words with a benchmark, held-out or acceptance prompt are dropped.
"""

import json
import random
import re
import sys
from pathlib import Path

from mlx_lm.tokenizer_utils import load as load_tokenizer

OUT = Path.home() / ".cache/ink-metal/research/draft"
TARGET = Path.home() / ".cache/ink-metal/target"
TOPICS = """Python programming|JavaScript and TypeScript|C and C++|Rust|Go|Java and Kotlin|SQL and databases
shell scripts|web pages with HTML and CSS|debugging a piece of broken code (include the code)
algorithms and data structures|unit tests and code review (include short code)|system design
data analysis with pandas|machine learning concepts|school algebra|geometry|probability and counting
calculus|number theory|word problems with several steps|logic puzzles|physics problems with numbers
chemistry|biology|medicine and health|astronomy|history|geography|economics and money
law and politics|philosophy|psychology|language learning and translation
grammar and rewriting a given text|summarising a given text (include the text)
extracting facts from a given text as JSON (include the text)|emails and letters
business plans and marketing|job interviews and careers|cooking|travel plans|sport and fitness
parenting and family|personal advice|short stories|poems and songs|film, books and music
games and quizzes|gardening and pets|home repair|cars and transport|science for children|statistics
computer networks and security|Linux administration|regular expressions and text processing
spreadsheets|engineering and electronics|environment and climate"""
CODE_ASKS = (
    "Explain what this module does and how its parts work together.",
    "Review this code. Name the three most important problems and show a fix for each.",
    "Write unit tests for the public functions in this code.",
    "Add type hints and short docstrings to the first function here and return it in full.",
    "Which functions here are hardest to understand, and how would you simplify them?",
)
MODULES = """argparse ast bisect calendar cmd code configparser contextlib copy csv dataclasses datetime dis enum
filecmp fractions functools getopt getpass glob graphlib gzip hashlib hmac imaplib inspect ipaddress
keyword linecache locale mailbox mimetypes netrc numbers operator optparse pathlib pickle pkgutil
platform plistlib poplib pprint profile queue random reprlib sched secrets selectors shelve signal
smtplib socketserver statistics string stringprep subprocess symtable tabnanny tarfile tempfile
threading timeit token trace traceback types uuid warnings wave weakref zipapp"""


def ask() -> None:
    asks = {}
    for i, topic in enumerate(TOPICS.replace("\n", "|").split("|")):
        for part in range(2):
            level = ("short and everyday", "longer, more specific and more demanding")[part]
            asks[f"ask-{i:02}-{part}|1"] = (
                f"Write 14 different messages that people might send to an AI assistant about {topic}. Make them "
                f"{level}, each complete in itself, with varied wording and varied kinds of task. Answer with a "
                "JSON array of strings and nothing else."
            )
    (OUT / "asks.json").write_text(json.dumps(asks))
    print(len(asks), "asks")


def runs(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + 5]) for i in range(len(words) - 4)}


def collect() -> None:
    sys.path.insert(0, "tools/research")
    tokenizer, rng = load_tokenizer(TARGET), random.Random(7)
    known: set[tuple[str, ...]] = set()
    for text in json.loads(Path("bench/prompts.json").read_text()).values():
        known |= runs(text)
    for entry in json.loads(Path("tests/accept_texts.json").read_text()).values():
        known |= runs(tokenizer.decode(entry["ids"][: entry["prompt"]][10:]))
    source = Path("tools/research/draft_common.py").read_text() + Path("tools/research/draft_texts.py").read_text()
    known |= runs(source)
    found, dropped = [], 0
    for line in (OUT / "asks.txt").read_text().splitlines():
        _, prompt, *ids = line.split()
        answer = tokenizer.decode([int(t) for t in ids[int(prompt) :]])
        for quoted in re.findall(r'"(?:[^"\\]|\\.)*"', answer.split("<|content_text|>")[-1]):
            try:
                text = json.loads(quoted, strict=False)
            except json.JSONDecodeError:
                continue
            if len(text) < 20:
                continue
            if runs(text) & known:
                dropped += 1
                continue
            known |= runs(text)
            found.append(text)
    rng.shuffle(found)
    library, code = Path(json.__file__).parent.parent, []
    for i, name in enumerate(MODULES.split()):
        path = library / f"{name}.py"
        if path.exists():
            text = path.read_text(errors="ignore")
            at = rng.randrange(max(len(text) - 9000, 1))
            code.append(f"{CODE_ASKS[i % len(CODE_ASKS)]}\n{text[at : at + rng.choice((3000, 6000, 9000))]}")
    every = max(len(found) // max(len(code), 1), 1)
    for i, text in enumerate(code):
        found.insert(i * (every + 1), text)
    (OUT / "tune.json").write_text(json.dumps({f"t{i:04}|0": text for i, text in enumerate(found)}))
    print(len(found), "prompts,", len(code), "with code,", dropped, "dropped as too close to a test")


if __name__ == "__main__":
    {"ask": ask, "collect": collect}[sys.argv[1]]()
