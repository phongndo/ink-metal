"""Test the CLI and the HTTP server with the fake engine in tests/fake_engine.cpp.

usage: python tests/server_test.py MODEL_DIR build/ink-fake
"""

import concurrent.futures
import contextlib
import http.client
import json
import os
import socket
import subprocess
import sys
import time

MODEL, INK = sys.argv[1:]
ENV = {k: v for k, v in os.environ.items() if k != "INK_API_KEY"}
failed = total = 0


def check(name, ok, info=None):
    global failed, total
    total += 1
    if not ok:
        failed += 1
        print(f"FAILED {name}: {info!r:.900}")


def cli(*args, stdin="", **env):
    r = subprocess.run(
        [INK, *args, "--model", MODEL], input=stdin, capture_output=True, text=True, env=ENV | env, timeout=120
    )
    return r.returncode, r.stdout, r.stderr


# Command line

code, out, err = cli("run", "Hello \U0001f600")
check(
    "run", (code, out) == (0, "Hello \U0001f600\n") and "Let me repeat that." in err and "new" in err, (code, out, err)
)
code, out, _ = cli("run", "-", stdin="from\nstdin <|end_message|>")
check("run reads stdin", (code, out) == (0, "from\nstdin <|end_message|>\n"), out)
code, out, _ = cli(
    "run",
    "PARAMS",
    "--temp",
    "0.5",
    "--top-p",
    ".9",
    "--top-k",
    "40",
    "--seed",
    "18446744073709551615",
    "--max-tokens",
    "77",
)
want = "temperature=0.5 top_p=0.9 top_k=40 seed=18446744073709551615 max_tokens=77\n"
check("sampling options", out == want, out)
check("random seeds", cli("run", "PARAMS")[1] != cli("run", "PARAMS")[1])
code, out, err = cli("run", "word " * 50, "--max-tokens", "20")
check("run stops at the limit", code == 0 and "token limit" in err, err)
code, out, err = cli(stdin="first\nsecond\n/reset\nthird\n")
check("chat", code == 0 and out.split() == ["first", "second", "third"], out)
reused = [int(line.split("tokens, ")[1].split()[0]) for line in err.splitlines() if "reused" in line]
check("chat reuses earlier turns", reused[1] > 25 and reused[2] < reused[1], reused)
code, out, err = cli(stdin="THROW\nafter\n")
check("chat goes on after an error", code == 0 and "the fake engine failed" in err and out == "after\n", (out, err))
code, out, err = cli("run", "x " * 400, "--ctx", "256")
check("run refuses a long prompt", code == 1 and "raise --ctx" in err, err)
for bad in (
    ["run"],
    ["run", "a", "b"],
    ["fly"],
    ["--port", "70000"],
    ["--temp", "x"],
    ["--temp", "nan"],
    ["--ctx"],
    ["-z"],
    ["--effort", "9"],
    ["--seed", "-1"],
):
    code, _, err = cli(*bad)
    check(f"usage error for {bad}", code in (1, 2) and err.startswith("ink: "), (code, err[:200]))
code, out, _ = cli("--help")
check("help", code == 0 and "ink serve" in out)
r = subprocess.run([INK, "run", "x", "--model", "/nowhere"], capture_output=True, text=True)
check("missing model", r.returncode == 1 and "cannot read /nowhere/tokenizer.json" in r.stderr, r.stderr)

# Server


@contextlib.contextmanager
def server(*args, **env):
    p = subprocess.Popen(
        [INK, "serve", "--model", MODEL, "--port", "0", *args], stderr=subprocess.PIPE, text=True, env=ENV | env
    )
    errors = p.stderr
    assert errors
    line = errors.readline()
    assert "listening" in line, line + errors.read()
    log = []
    with concurrent.futures.ThreadPoolExecutor(1) as reader:
        reader.submit(lambda: log.extend(errors))
        try:
            yield int(line.split("/v1")[0].rsplit(":", 1)[1]), log
            check("the server is still running", p.poll() is None, log)
        finally:
            p.terminate()
            p.wait()
    check("nothing for the sanitizers", not any("Sanitizer" in x or "runtime error" in x for x in log), log)


def request(port, method, path, body=None, **headers):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    data = json.dumps(body) if isinstance(body, dict) else body
    c.request(method, path, data, {k.replace("_", "-"): v for k, v in headers.items()})
    r = c.getresponse()
    return r.status, r.read().decode()


def complete(text, headers=None, **kw):
    body = {"model": "any", "messages": [{"role": "user", "content": text}]} | kw
    status, answer = request(port, "POST", "/v1/chat/completions", body, **headers or {})
    if not kw.get("stream") or status != 200:
        return status, json.loads(answer)
    events = [e.removeprefix("data: ") for e in answer.split("\n\n") if e]
    check("the stream ends with [DONE]", events[-1] == "[DONE]" or "error" in events[-1], events[-1])
    return status, [json.loads(e) for e in events if e != "[DONE]"]


def raw(data, wait=5.0):
    """Send bytes as they are and return all that comes back."""
    with socket.create_connection(("127.0.0.1", port), timeout=wait) as s:
        s.sendall(data)
        out = b""
        with contextlib.suppress(TimeoutError, ConnectionResetError):
            while part := s.recv(65536):
                out += part
        return out


def joined(events, key):
    return "".join(c["delta"].get(key) or "" for e in events for c in e["choices"])


tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
two_calls = "RAW <|message_model|><|content_text|>On it.<|end_message|>"
for args in ('{"b":1,"a":"\u00e9"}', "{}"):
    two_calls += f'<|message_model|>f<|content_invoke_tool_json|>{{"name":"f","args":{args}}}<|end_message|>'
two_calls += "<|content_model_end_sampling|>"

with server("--ctx", "4096", "--temp", "0.25", "--seed", "5") as (port, log):
    status, body = request(port, "GET", "/v1/models?x=1")
    model = json.loads(body)["data"][0]
    check("models", (status, model["id"], model["context_length"]) == (200, "inkling-2-mini", 4096), body)

    status, a = complete("Hello \U0001f600 <|end_message|>")
    choice, usage = a["choices"][0], a["usage"]
    want = {
        "role": "assistant",
        "content": "Hello \U0001f600 <|end_message|>",
        "reasoning_content": "Let me repeat that.",
    }
    check("answer", status == 200 and choice == {"index": 0, "message": want, "finish_reason": "stop"}, a)
    check("usage", usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"], usage)
    check(
        "reasoning tokens",
        0 < usage["completion_tokens_details"]["reasoning_tokens"] < usage["completion_tokens"],
        usage,
    )
    check("ids differ", a["id"] != complete("Hello")[1]["id"])

    long = "One two \U0001f468\u200d\U0001f469\u200d\U0001f467 three. " * 20
    _, events = complete(long, stream=True, stream_options={"include_usage": True})
    check("streamed text", joined(events, "content") == long and len(events) > 20, events)
    check("streamed reasoning", joined(events, "reasoning_content") == "Let me repeat that.")
    check("first event", events[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}, events[0])
    reasons = [c["finish_reason"] for e in events for c in e["choices"]]
    check("finish reason only at the end", reasons[-1] == "stop" and not any(reasons[:-1]), reasons)
    check("streamed usage", events[-1]["choices"] == [] and events[-1]["usage"]["completion_tokens"] > 50, events[-1])
    check("no usage unless asked", "usage" not in complete("a", stream=True)[1][-1])

    a = [complete(long)[1] for _ in range(2)][1]
    check(
        "the same prompt is reused",
        a["usage"]["prompt_tokens_details"]["cached_tokens"] == a["usage"]["prompt_tokens"] - 1,
        a["usage"],
    )

    _, a = complete(two_calls, tools=tools)
    m = a["choices"][0]["message"]
    f = [c["function"] for c in m["tool_calls"]]
    check("tool calls", f == [{"name": "f", "arguments": '{"b":1,"a":"\u00e9"}'}, {"name": "f", "arguments": "{}"}], a)
    check("text before tool calls", (m["content"], a["choices"][0]["finish_reason"]) == ("On it.", "tool_calls"), a)
    check("tool call ids", len({c["id"] for c in m["tool_calls"]}) == 2 and "index" not in m["tool_calls"][0], m)
    _, events = complete(two_calls, tools=tools, stream=True)
    calls = [c for e in events for x in e["choices"] for c in x["delta"].get("tool_calls", [])]
    check("streamed tool calls", [c["index"] for c in calls] == [0, 1] and [c["function"] for c in calls] == f, calls)
    check("streamed finish reason", events[-1]["choices"][0]["finish_reason"] == "tool_calls", events[-1])
    _, a = complete(two_calls, tools=tools, parallel_tool_calls=False)
    check("one tool call at a time", len(a["choices"][0]["message"]["tool_calls"]) == 1, a)
    back = [
        {"role": "user", "content": "go"},
        m,
        {"role": "tool", "tool_call_id": m["tool_calls"][0]["id"], "content": "ok"},
    ]
    status, a = complete("", messages=[*back, {"role": "user", "content": "and?"}], tools=tools)
    check("tool results", status == 200 and a["choices"][0]["message"]["content"] == "and?", a)

    def content(**kw):
        return complete("PARAMS", **kw)[1]["choices"][0]["message"]["content"]

    check("server defaults", content() == "temperature=0.25 top_p=1 top_k=0 seed=5 max_tokens=4294967295", content())
    got = content(temperature=0, top_p=0.5, top_k=7, seed=-1, max_completion_tokens=300)
    check("request parameters", got == "temperature=0 top_p=0.5 top_k=7 seed=18446744073709551615 max_tokens=300", got)
    check("null parameters", content(temperature=None, stop=None, tools=None, seed=None, stream=None) == content())

    _, a = complete("word " * 50, max_tokens=20)
    check("max_tokens", (a["usage"]["completion_tokens"], a["choices"][0]["finish_reason"]) == (20, "length"), a)
    for stream in (False, True):
        _, a = complete("alpha beta \u4e2d\u6587 gamma delta", stop=["zzz", "\u6587 gam"], stream=stream)
        text = joined(a, "content") if stream else a["choices"][0]["message"]["content"]
        reason = a[-1 if stream else 0]["choices"][0]["finish_reason"] if stream else a["choices"][0]["finish_reason"]
        check(f"stop string, stream={stream}", (text, reason) == ("alpha beta \u4e2d", "stop"), a)
        _, a = complete("alpha gam", stop="gamma", stream=stream)
        text = joined(a, "content") if stream else a["choices"][0]["message"]["content"]
        check(f"almost a stop string, stream={stream}", text == "alpha gam", a)

    status, a = complete("THROW")
    check("engine failure", status == 500 and "fake engine failed" in a["error"]["message"], a)
    status, events = complete("THROW", stream=True)
    check("engine failure in a stream", "fake engine failed" in events[-1]["error"]["message"], events)
    status, a = complete("x " * 5000)
    check("prompt too long", (status, a["error"]["code"]) == (400, "context_length_exceeded"), a)
    status, a = complete(
        "a",
        max_tokens=5,
        stream=True,
        messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}],
    )
    check("image", status == 400 and "image input is not supported" in a["error"]["message"], a)
    refused: list[dict[str, object]] = [
        {"messages": []},
        {"messages": "hi"},
        {"n": 2},
        {"logprobs": True},
        {"temperature": -1},
        {"temperature": "1"},
        {"top_p": 2},
    ]
    refused += [
        {"max_tokens": 0},
        {"max_tokens": 1.5},
        {"tool_choice": "required"},
        {"response_format": {"type": "json_object"}},
    ]
    refused += [{"reasoning_effort": "huge"}, {"stop": 5}, {"stream": "yes"}, {"top_k": -1}, {"presence_penalty": 1}]
    for bad in refused:
        status, a = complete("a", **bad)
        check(f"refuse {bad}", status == 400 and a["error"]["message"], (status, a))
    for bad in ("", "{", "[]", "null", "[" * 100000, '{"messages": 1}'):
        status, answer = request(port, "POST", "/v1/chat/completions", bad)
        check(f"refuse body {bad[:20]!r}", status == 400 and "error" in json.loads(answer), (status, answer))
    status, answer = request(
        port, "POST", "/v1/chat/completions", b'{"messages": [{"role": "user", "content": "a\xff\xf0\x9fb"}]}'
    )
    check(
        "invalid UTF-8",
        status == 200 and json.loads(answer)["choices"][0]["message"]["content"] == "a\ufffd\ufffdb",
        answer,
    )

    check("404", request(port, "GET", "/nope")[0] == 404)
    check(
        "405",
        request(port, "GET", "/v1/chat/completions")[0] == 405 and request(port, "POST", "/v1/models", "{}")[0] == 405,
    )
    check("web pages are refused", request(port, "GET", "/v1/models", Origin="https://example.com")[0] == 403)
    check("local pages are not", request(port, "GET", "/v1/models", Origin="http://localhost:3000")[0] == 200)
    check(
        "rebinding is refused",
        request(port, "GET", "/v1/models", Origin=f"http://localhost.example.com:{port}")[0] == 403,
    )

    head = b"POST /v1/chat/completions HTTP/1.1\r\n"
    for name, data, want in (
        ("huge body", head + b"Content-Length: 99999999999\r\n\r\n", b"413"),
        ("absurd length", head + b"Content-Length: 99999999999999999999999\r\n\r\n", b"413"),
        ("body above the limit", head + b"Content-Length: 16777217\r\n\r\n" + b" " * 1000000, b"413"),
        ("negative length", head + b"Content-Length: -5\r\n\r\n", b"411"),
        ("no length", head + b"\r\n", b"411"),
        ("two lengths", head + b"Content-Length: 5\r\nContent-Length: 6\r\n\r\n", b"400"),
        ("chunked", head + b"Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n", b"411"),
        ("huge head", head + b"X: " + b"a" * 100000, b"431"),
        ("no HTTP", b"hello\r\n\r\n", b"400"),
        ("header without colon", b"GET /v1/models HTTP/1.1\r\nbroken\r\n\r\n", b"400"),
    ):
        got = raw(data)
        check(name, got.startswith(b"HTTP/1.1 " + want), got[:200])
    check("empty connection", raw(b"", 0.2) == b"")
    body = b'{"messages": [{"role": "user", "content": "hi"}]}'
    got = raw(head + b"Expect: 100-continue\r\nContent-Length: %d\r\n\r\n" % len(body))
    check("100-continue", got.startswith(b"HTTP/1.1 100 Continue\r\n\r\n"), got)

    # The fake engine aborts if two answers overlap.
    with concurrent.futures.ThreadPoolExecutor(12) as pool:
        got = [a["choices"][0]["message"]["content"] for _, a in pool.map(complete, [f"number {i}" for i in range(24)])]
        check("many clients", got == [f"number {i}" for i in range(24)], got)
    for stream in (True, False):  # 1000 words take 20 seconds
        body = json.dumps({"messages": [{"role": "user", "content": "SLOW 1000"}], "stream": stream}).encode()
        s = socket.create_connection(("127.0.0.1", port))
        s.sendall(head + b"Content-Length: %d\r\n\r\n" % len(body) + body)
        time.sleep(0.5)
        check("models while busy", request(port, "GET", "/v1/models")[0] == 200)
        s.close()
        t0 = time.time()
        check(
            f"generation stops when the client leaves, stream={stream}",
            complete("next")[0] == 200 and time.time() - t0 < 5,
            time.time() - t0,
        )
check("the log has no content", not any("alpha" in x or "number" in x for x in log), log)

with server(INK_API_KEY="secret") as (port, _):
    check("no key", request(port, "GET", "/v1/models")[0] == 401 and complete("a")[0] == 401)
    check(
        "wrong key",
        all(
            request(port, "GET", "/v1/models", Authorization=f"Bearer {k}")[0] == 401
            for k in ("", "secre", "secretx", "Secret")
        ),
    )
    check("right key", complete("a", {"Authorization": "Bearer secret"})[0] == 200)
code, _, err = cli("serve", "--host", "0.0.0.0", "--port", "0")
check("a public address needs a key", code == 1 and "INK_API_KEY" in err, err)
with server("--host", "0.0.0.0", INK_API_KEY="secret") as (port, _):
    check("a public address with a key", request(port, "GET", "/v1/models", Authorization="Bearer secret")[0] == 200)

print(f"cli and server: {total - failed} of {total} checks passed")
sys.exit(failed > 0)
