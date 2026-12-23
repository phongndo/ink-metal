"""The acceptance test's texts, their references, and what other builds of the model score on them.

usage: cut_accept.py gen                      three conversations, answered by the original weights
       cut_accept.py texts                    tests/accept_texts.json: these and the study's 33 short prompts
       cut_accept.py ref FOLDER               a reference per text for tests/forward.cpp, from the original in float32
       cut_accept.py original|oq4e FOLDER OUT.tsv     scores as tests/forward.cpp writes them for the engine

`ref` writes the layout that tests/forward.cpp describes, with the answer rows only and no states. It evaluates in small
steps: three times 1900 rows of logits at once made the Mac swap. The numbers are those of reference.py, bit for bit,
but for a last step of a single row, whose log-probabilities differed by up to 0.005.
"""

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from cut_lib import OUT, Meter, generate
from cut_ref import load_omlx
from mlx_lm.tokenizer_utils import load as load_tokenizer
from probe import TARGET, load_target

TALKS, TEXTS = OUT / "tokens-accept.json", Path("tests/accept_texts.json")
TURN, ANSWER = 640, 512
TOP, ROWS = 128, 128
# The last question of each is the test; the earlier answers make its prompt long.
CONVERSATIONS = {
    "code": (
        "Write an LRU cache in Python with a doubly linked list and a dict, without OrderedDict. Include type hints.",
        "Add a time to live per entry, and make it safe to use from several threads.",
        "Now write pytest tests for it that do not sleep, and point out any bug that you notice in the code above.",
    ),
    "math": (
        "An urn holds 5 red and 7 blue balls. Balls are drawn without replacement. Find the expected number of draws "
        "until the second red ball appears, with a proof.",
        "Generalise it to r red and b blue balls and the k-th red ball. Check the formula on two small cases.",
        "What is the variance of that number of draws? Derive it from the gaps between red balls.",
    ),
    "chat": (
        "I have been offered a job in another city. It pays 20 percent more, but my friends and my mother live here. "
        "How should I think about it?",
        "My mother is 71 and healthy, but she lives alone. My partner can work from anywhere and likes the idea.",
        "Suppose I say yes. How do I tell my mother, and what could we set up in the first three months?",
    ),
}


def message(text: str) -> dict:
    """The assistant message in a decoded answer."""
    if "<|content_text|>" not in text:
        text += "<|content_text|>"  # cut off while it was thinking
    thought, _, said = text.rpartition("<|content_text|>")
    out = {"role": "assistant", "content": said.split("<|end_message|>")[0].strip()}
    if "<|content_thinking|>" in thought:
        out["reasoning_content"] = thought.split("<|content_thinking|>")[1].split("<|end_message|>")[0].strip()
    return out


def write_talks() -> None:
    begin = time.time()
    done = json.loads(TALKS.read_text()) if TALKS.exists() else {}
    model, tokenizer = load_target(), load_tokenizer(TARGET)
    for seed, (key, turns) in enumerate(CONVERSATIONS.items()):
        if key in done:
            continue
        messages = done.setdefault(f"{key} so far", [])
        for i, turn in list(enumerate(turns))[len(messages) // 2 :]:
            if time.time() - begin > 170:
                print("run again to go on")
                return
            messages.append({"role": "user", "content": turn})
            prompt = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, reasoning_effort=0.2, tokenize=True
            )
            last = i == len(turns) - 1
            ids = generate(model, prompt, ANSWER if last else TURN, None if key == "code" else seed)
            messages.append(message(tokenizer.decode(ids[len(prompt) :])))
            print(key, i, len(prompt), len(ids) - len(prompt), f"{time.time() - begin:.0f}s", flush=True)
            if last:
                done[key] = {"prompt": len(prompt), "ids": ids}
            TALKS.write_text(json.dumps(done))


def collect_texts() -> None:
    texts = {}
    for file in ("bench", "eval"):
        texts |= json.loads((OUT / f"tokens-{file}.json").read_text())
    talks = json.loads(TALKS.read_text())
    texts |= {f"talk-{key}": talks[key] for key in CONVERSATIONS}
    lines = (f'  "{k}": {json.dumps({"prompt": v["prompt"], "ids": v["ids"]})}' for k, v in texts.items())
    TEXTS.write_text("{\n" + ",\n".join(lines) + "\n}\n")
    print(len(texts), "texts,", sum(len(v["ids"]) - v["prompt"] for v in texts.values()), "answer tokens")


def answer_rows(model, prompt: int, ids: list[int]):
    """Log-probs of all tokens, for a few rows at a time, from the row that predicts the answer's first token on."""
    meter = Meter(model, {"text": {"prompt": prompt, "ids": ids}})
    h, _, _ = meter.hidden(["text"])
    for at in range(prompt - 1, len(ids), ROWS):
        yield meter.log_probs(h[0, at : min(at + ROWS, len(ids))]).astype(mx.float32)
    mx.clear_cache()


def write_references(folder: Path) -> None:
    folder.mkdir(exist_ok=True)
    model = load_target(mx.float32)
    for name, text in json.loads(TEXTS.read_text()).items():
        tops, bests = [], []
        for lp in answer_rows(model, text["prompt"], text["ids"]):
            top = mx.argpartition(-lp, TOP, axis=-1)[:, :TOP]
            best = mx.take_along_axis(lp, top, -1)
            mx.eval(top, best)
            tops.append(np.array(top, dtype=np.uint32))
            bests.append(np.array(best))
        head = np.array([len(text["ids"]), text["prompt"], TOP, 0, *text["ids"]], dtype=np.uint32)
        (folder / f"{name}.bin").write_bytes(b"".join(a.tobytes() for a in (head, *tops, *bests)))
    print(f"references in {folder}, peak {mx.get_peak_memory() / 1e9:.1f} GB")


def read_reference(path: Path) -> tuple[int, list[int], np.ndarray, np.ndarray]:
    """Prompt length, tokens, and the top ids and log-probs of the answer rows."""
    raw = np.fromfile(path, dtype=np.uint32)
    rows, prompt, k = (int(n) for n in raw[:3])
    top, best = raw[4 + rows :].reshape(2, rows - prompt + 1, k)
    return prompt, raw[4 : 4 + rows].tolist(), top, best.view(np.float32)


def score(name: str, folder: Path, out: Path) -> None:
    model = load_omlx() if name == "oq4e" else load_target()
    lines = ["text\trows\tkl\ttop1\tworst"]
    for text in json.loads(TEXTS.read_text()):
        prompt, ids, top, best = read_reference(folder / f"{text}.bin")
        kl, same, at = [], 0, 0
        for lp in answer_rows(model, prompt, ids):
            p, chosen = mx.array(best[at : at + ROWS]), mx.array(top[at : at + ROWS])
            kl += mx.sum(mx.exp(p) * (p - mx.take_along_axis(lp, chosen, -1)), -1).tolist()
            first = mx.take_along_axis(chosen, mx.argmax(p, -1, keepdims=True), -1)[:, 0]
            same += int((mx.argmax(lp, -1) == first).sum().item())
            at += ROWS
        lines.append(f"{text}\t{len(kl)}\t{np.mean(kl):.6g}\t{same}\t{max(kl):.6g}")
        print(lines[-1], flush=True)
    out.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["gen"]:
            write_talks()
        case ["texts"]:
            collect_texts()
        case ["ref", folder]:
            write_references(Path(folder))
        case [("original" | "oq4e") as name, folder, out]:
            score(name, Path(folder), Path(out))
        case _:
            sys.exit(__doc__)
