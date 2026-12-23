"""Test the server with the real model: answers, reuse of earlier turns, tools, sampling and broken connections.

usage: python tests/real_test.py MODEL_DIR build/ink   (needs about 20 GB of free memory; run it through tools/guard.py)
"""

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

MODEL, INK = sys.argv[1:]
PORT = 8137
failed = 0


def check(name, ok, info=""):
    global failed
    failed += not ok
    print(f"{'ok    ' if ok else 'FAILED'} {name} {str(info)[:300]!r}", flush=True)


def post(**body):
    data = json.dumps({"model": "ink"} | body).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions", data, {"Content-Type": "application/json"}
    )
    return urllib.request.urlopen(request, timeout=300)


def ask(messages, **options):
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    start = time.perf_counter()
    with post(messages=messages, **options) as r:
        d = json.load(r)
    return d["choices"][0]["message"], d["usage"], time.perf_counter() - start


server = subprocess.Popen([INK, "serve", "--model", MODEL, "--port", str(PORT)])
try:
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models").read()
            break
        except OSError:
            if server.poll() is not None:
                sys.exit("the server stopped")
            time.sleep(0.5)

    chat = [{"role": "user", "content": "What is 17 * 23? Then name the capital of Portugal."}]
    m, usage, _ = ask(chat, temperature=0, max_tokens=600)
    check("arithmetic and fact", "391" in m["content"] and "Lisbon" in m["content"], m["content"])
    chat += [m, {"role": "user", "content": "Add 9 to that product. Answer with the number only."}]
    m, usage, _ = ask(chat, temperature=0, max_tokens=600)
    check("second turn", "400" in m["content"], (m["content"], usage))

    weather = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather", "parameters": weather}}]
    question = [{"role": "user", "content": "What is the weather in Oslo right now?"}]
    m, usage, _ = ask(question, tools=tools, temperature=0, max_tokens=600)
    call = (m.get("tool_calls") or [{"function": {}}])[0]["function"]
    check("tool call", call.get("name") == "get_weather" and "Oslo" in call.get("arguments", ""), m)

    story = "Write two sentences about a lighthouse."
    texts = [ask(story, temperature=1, seed=s, max_tokens=300)[0]["content"] for s in (1, 1, 2)]
    check("the same seed repeats, another differs", texts[0] == texts[1] != texts[2], texts)
    m, _, _ = ask(story, temperature=0.8, top_p=0.9, top_k=50, seed=3, max_tokens=300)
    check("top_p and top_k", len(m["content"]) > 40, m["content"])

    corpus = Path("bench/corpus.txt").read_text()
    text = corpus[:12000] + "\nThe password of the lighthouse is mango-42.\n" + corpus[12000:24000]
    m, usage, seconds = ask(
        text + "\nWhat is the password of the lighthouse? Answer briefly.", temperature=0, max_tokens=1500
    )
    check("fact in a long prompt", "mango-42" in m["content"], (m["content"], usage, f"{seconds:.1f} s"))

    r = post(messages=[{"role": "user", "content": "Count to five hundred."}], stream=True, max_tokens=4000)
    for _ in range(12):
        r.readline()
    r.close()
    m, _, seconds = ask("Say only the word hello.", temperature=0, max_tokens=200)
    check("after a broken connection", "hello" in m["content"].lower() and seconds < 10, (m["content"], seconds))
finally:
    server.terminate()
    try:
        server.wait(10)
    except subprocess.TimeoutExpired:
        server.kill()

# Drafting must not change what is sampled: the same seed gives the same text without it.
run = [INK, "run", "Invent a name for a tea shop and explain it.", "--model", MODEL]
run += ["--seed", "11", "--effort", "none", "--max-tokens", "300"]
for options in (["--temp", "1"], ["--temp", "0.8", "--top-p", "0.9", "--top-k", "40"], ["--temp", "0"]):
    texts = [
        subprocess.run([*run, "--draft", mode, *options], capture_output=True, text=True, check=True).stdout
        for mode in ("none", "chain")
    ]
    check(f"drafting repeats plain decoding, {' '.join(options)}", texts[0] == texts[1] and len(texts[0]) > 200, texts)
sys.exit(1 if failed else 0)
