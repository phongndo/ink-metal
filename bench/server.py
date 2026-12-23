"""Times any OpenAI-compatible server for this model on this Mac, with the prompts and settings of omlx.py.

usage: server.py PORT MODEL ROUNDS -- SERVER COMMAND...
Starts the server and stops it. MODEL is the name it expects, or "auto" for the first one it lists. Compares engines as
a client sees them; look up the fastest settings of each first.
"""

import argparse
import json
import pathlib
import signal
import statistics
import subprocess
import sys
import time
import urllib.request

import omlx

HERE = pathlib.Path(__file__).parent
REST = 3  # seconds before each request


def models(port: int) -> list[str]:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models") as r:
        return [m["id"] for m in json.load(r)["data"]]


def wait(server: subprocess.Popen, port: int) -> list[str]:
    for _ in range(400):
        if server.poll() is not None:
            sys.exit("the server ended")
        try:
            return models(port)
        except OSError:
            time.sleep(1)
    sys.exit("the server did not start")


def measure(model: str, rounds: int) -> None:
    omlx.chat(model, "Say hello.", 32, REST)
    prompts = json.loads((HERE / "prompts.json").read_text())
    rates = {name: [] for name in prompts}
    for _ in range(rounds):
        for name, text in prompts.items():
            _, _, n, seconds, _ = omlx.chat(model, text, 384, REST)
            rates[name].append((n - 1) / seconds)
    medians = {name: statistics.median(r) for name, r in rates.items()}
    for name, rate in medians.items():
        print(f"  {name:12s} {rate:7.2f} tok/s")
    print(f"short aggregate {statistics.harmonic_mean(medians.values()):.2f} tok/s", flush=True)
    corpus = (HERE / "corpus.txt").read_text()
    lead = 0  # another number in front of each text, so that the server cannot reuse the one before
    for chars in (7000, 20000):
        reading = []
        for _ in range(2):
            prompt, first, *_ = omlx.chat(model, f"[{lead}] Summarise this code.\n" + corpus[:chars], 24, REST)
            reading.append(prompt / first)
            lead += 1
        print(f"  prefill {prompt} tokens: {statistics.median(reading):.1f} tok/s", flush=True)
    prompt, _, n, seconds, _ = omlx.chat(model, "Summarise this code.\n" + corpus[:20000], 192, REST)
    print(f"  decode after {prompt} tokens: {(n - 1) / seconds:.2f} tok/s")


def main() -> None:
    ap = argparse.ArgumentParser(usage=(__doc__ or "").split("usage: ")[1].split("\n")[0])
    ap.add_argument("port", type=int)
    ap.add_argument("model")
    ap.add_argument("rounds", type=int)
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    omlx.PORT = a.port
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    server = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        names = wait(server, a.port)
        measure(names[0] if a.model == "auto" else a.model, a.rounds)
    finally:
        server.send_signal(signal.SIGTERM)
        try:
            server.wait(25)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    main()
