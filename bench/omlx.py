"""Baseline: time oMLX on the fixed prompts. Raw rates only, greedy, nothing cached between requests.

usage: omlx.py MODELS_DIR MODEL {plain|spec} [--tokens N]
Starts its own server with the SSD prompt cache off, and stops it.
"""

import argparse
import json
import pathlib
import signal
import statistics
import subprocess
import tempfile
import time
import urllib.request

ENV = pathlib.Path.home() / ".cache/ink-metal/omlx-env/bin"
PORT = 8123


def post(path, body):
    r = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    return urllib.request.urlopen(r, timeout=600)


def chat(model, text, n, rest=0):
    """Returns (prompt tokens, seconds to first token, output tokens, seconds after it, text)."""
    time.sleep(rest)
    t0 = time.perf_counter()
    first = last = None
    out = []
    usage = None
    with post(
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": text}],
            "max_tokens": n,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    ) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            usage = d.get("usage") or usage
            for c in d.get("choices", []):
                s = (c["delta"].get("reasoning_content") or "") + (c["delta"].get("content") or "")
                if s:
                    last = time.perf_counter()
                    first = first or last
                    out.append(s)
    if usage is None or first is None or last is None:
        raise RuntimeError("oMLX returned no text")
    return usage["prompt_tokens"], first - t0, usage["completion_tokens"], last - first, "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("model")
    ap.add_argument("mode", choices=["plain", "spec"])
    ap.add_argument("--tokens", type=int, default=384)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--save")
    ap.add_argument("--rest", type=int, default=0, help="seconds before each request, to stay cool")
    ap.add_argument("--only", choices=["short", "long"])
    a = ap.parse_args()
    base = tempfile.mkdtemp(prefix="omlx-")
    (pathlib.Path(base) / "model_settings.json").write_text(
        json.dumps({"version": 4, "models": {a.model: {"mtp_enabled": a.mode == "spec"}}})
    )
    log = (pathlib.Path(base) / "log").open("w")
    srv = subprocess.Popen(
        [
            ENV / "omlx",
            "serve",
            "--model-dir",
            a.dir,
            "--port",
            str(PORT),
            "--no-cache",
            "--no-hf-cache",
            "--headless",
            "--base-path",
            base,
        ],
        stdout=log,
        stderr=log,
    )
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models").read()
                break
            except OSError:
                time.sleep(1)
        chat(a.model, "Say hello.", 32, a.rest)
        P = json.loads(pathlib.Path("bench/prompts.json").read_text())
        rates = {k: [] for k in P}
        texts = {}
        total = 0
        for _ in range(0 if a.only == "long" else a.rounds):
            for k, text in P.items():
                _, _, n, s, out = chat(a.model, text, a.tokens, a.rest)
                rates[k].append((n - 1) / s)
                total += n
                texts[k] = out
        med = {k: statistics.median(v) for k, v in rates.items() if v}
        for k, v in med.items():
            print(f"  {k:12s} {v:7.2f} tok/s")
        if med:
            print(f"{a.mode} aggregate {len(med) / sum(1 / v for v in med.values()):.2f} tok/s, {total} tokens in all")
        corpus = pathlib.Path("bench/corpus.txt").read_text()
        for chars in () if a.only == "short" else (7000, 20000):
            r = []
            for i in range(2):
                p, ttft, _, _, _ = chat(a.model, f"[{i}] Summarise this code.\n" + corpus[:chars], 24, a.rest)
                r.append(p / ttft)
            print(f"  prefill {p} tokens: {statistics.median(r):.1f} tok/s")
        if a.only != "short":
            p, _, n, s, _ = chat(a.model, "Summarise this code.\n" + corpus[:chars], 192, a.rest)
            print(f"  decode after {p} tokens: {(n - 1) / s:.2f} tok/s")
        if a.save:
            pathlib.Path(a.save).write_text(json.dumps(texts))
        print("log:", base)
    finally:
        srv.send_signal(signal.SIGTERM)
        try:
            srv.wait(20)
        except subprocess.TimeoutExpired:
            srv.kill()


if __name__ == "__main__":
    main()
