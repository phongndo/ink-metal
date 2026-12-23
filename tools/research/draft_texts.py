"""Prompts for longer texts, half of them copy-heavy, that the engine itself writes (CPU only; writes prompts.json).

"tune-" texts may be used to fit constants, "test-" texts and the benchmark only to report.
usage: .venv/bin/python tools/research/draft_texts.py, then build and run draft_text.cpp
"""

import difflib
import fnmatch
import heapq
import inspect
import json
import shlex
import shutil
import textwrap
from pathlib import Path

OUT = Path.home() / ".cache/ink-metal/research/draft"

CONFIG = """{
  "service": "orders", "port": 8080, "log_level": "info",
  "database": {"host": "db.internal", "port": 5432, "pool": {"min": 2, "max": 10}, "timeout_s": 30},
  "cache": {"host": "cache.internal", "port": 6379, "ttl_s": 300},
  "routes": [
    {"path": "/orders", "methods": ["GET", "POST"], "auth": true},
    {"path": "/orders/{id}", "methods": ["GET", "PATCH", "DELETE"], "auth": true},
    {"path": "/health", "methods": ["GET"], "auth": false}
  ]
}"""
LETTER = """Dear Mr Okafor, thank you for you're letter of 3 March. We has reviewed the invoice and agree that the
delivery charge were added twice. A corrected invoice is attach. The amount of 84.50 will be refund to your account
within five working day. We are sorry for the inconvenience this have caused and have changed our process so that
charges is checked by a second person before a invoice is sent. If you has any further question, please contact me
direct on the number below. Yours sincerely, Hanna Lindqvist, Accounts"""
SCRIPT = """function renderCart(items, el) {
  var html = '';
  var total = 0;
  for (var i = 0; i < items.length; i++) {
    var item = items[i];
    var line = item.price * item.qty;
    total += line;
    html += '<li>' + item.name + ' x' + item.qty + ' <b>' + line.toFixed(2) + '</b></li>';
  }
  if (items.length === 0) { html = '<li>Your cart is empty</li>'; }
  el.innerHTML = '<ul>' + html + '</ul><p>Total: ' + total.toFixed(2) + '</p>';
  document.querySelector('#count').textContent = items.length;
}"""
RING = """struct ring { int *data; int head, tail, cap; };
/* add x; returns 0 when full */
int ring_push(struct ring *r, int x) {
    int next = (r->head + 1) % r->cap;
    if (next == r->tail) return 0;   /* full */
    r->data[r->head] = x;
    r->head = next;
    return 1;
}
/* take the oldest value into *x; returns 0 when empty */
int ring_pop(struct ring *r, int *x) {
    if (r->head == r->tail) return 0;   /* empty */
    *x = r->data[r->tail];
    r->tail = (r->tail + 1) % r->cap;
    return 1;
}"""
STAFF = """name,team,start,city
Ines Duarte,Platform,2019-04-01,Lisbon
Tomasz Wilk,Payments,2021-09-13,Gdansk
Aiko Mori,Platform,2020-01-20,Osaka
Samuel Boateng,Support,2022-06-06,Accra
Greta Holm,Payments,2018-11-05,Aarhus
Luis Prado,Support,2023-02-27,Quito"""
SCHEMA = """CREATE TABLE users (id INT, email TEXT, created TEXT);
CREATE TABLE posts (id INT, user_id INT, title TEXT, body TEXT, created TEXT);
CREATE TABLE comments (id INT, post_id INT, user_id INT, body TEXT, created TEXT);
CREATE TABLE likes (user_id INT, post_id INT, created TEXT);"""


def source(*functions) -> str:
    return "\n\n".join(inspect.getsource(f) for f in functions)


COPY = {
    "tune-hints": f"Add type hints to these functions and return all of the code:\n\n{source(textwrap.dedent)}",
    "tune-config": f"Rename the service to 'billing', raise the pool maximum to 25 and add a POST-only route /refunds "
    f"with auth. Return the whole file.\n\n{CONFIG}",
    "tune-ring": f"Add a ring_size function and make ring_push overwrite the oldest value when full. Return the whole "
    f"file.\n\n{RING}",
    "tune-letter": f"Correct the grammar and spelling, change nothing else, and list your changes:\n\n{LETTER}",
    "tune-heap": f"There may be a bug in one of these functions. Check them and return the final code.\n\n"
    f"{source(heapq.nsmallest)}",
    "tune-rename": f"Rename `chunks` to `pieces` and `cur_line` to `line` everywhere and print the whole method:\n\n"
    f"{source(textwrap.TextWrapper._wrap_chunks)}",
    "tune-quote": f"Quote the second and the third paragraph word for word, then summarise each in one sentence.\n\n"
    f"{heapq.__about__[:3000]}",
    "test-rename": f"Rename `real_dst` to `target` and `src` to `origin`, then print the whole function:\n\n"
    f"{source(shutil.move)}",
    "test-quote": f"Which paragraph explains junk? Quote it exactly, then quote the last paragraph exactly.\n\n"
    f"{(inspect.getdoc(difflib.SequenceMatcher) or '')[:3500]}",
    "test-match": f"Add an `invert` option that returns what does not match, and return the complete code:\n\n"
    f"{source(fnmatch.fnmatch, fnmatch.filter)}",
    "test-cart": f"Modernise this to ES2022 without changing what it does. Return the whole function.\n\n{SCRIPT}",
    "test-staff": f"Convert this to a Markdown table sorted by start date, then to a JSON array.\n\n{STAFF}",
    "test-schema": f"Add primary keys, foreign keys, NOT NULL where sensible and proper date types. Return the full "
    f"schema and explain each change.\n\n{SCHEMA}",
    "test-split": f"Explain this function line by line, quoting each line before you explain it:\n\n"
    f"{source(shlex.join, shlex.split)}",
}
OTHER = {
    "tune-parser": "Write a small expression parser and evaluator in Python for + - * / and parentheses, with tests.",
    "tune-coins": "How many ways are there to make 50 cents from coins of 1, 5, 10 and 25 cents? Show the reasoning.",
    "tune-tea": "Tell me how black, green and oolong tea differ and how to brew each one well.",
    "tune-sail": "Write a short dialogue between two sailors who disagree about an approaching storm.",
    "test-limiter": "Implement a token bucket rate limiter in TypeScript with a unit test, and explain the edge cases.",
    "test-dice": "Two fair dice are rolled until the sum is 7 or 11. What is the chance that 11 comes first?",
    "test-sleep": "Why do we sleep? Explain the main theories and what the evidence says for each.",
    "test-plan": "Plan a weekend workshop on bread baking for ten beginners, with a schedule and a shopping list.",
}


def main() -> None:
    prompts = {f"{k}|{t}": v for texts in (COPY, OTHER) for k, v in texts.items() for t in (0, 1)}
    (OUT / "prompts.json").write_text(json.dumps(prompts))
    print(len(prompts), "texts", {k: len(v) for k, v in COPY.items()})


if __name__ == "__main__":
    main()
