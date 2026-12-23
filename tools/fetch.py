#!/usr/bin/env python3
"""Download checkpoints once, straight to their final path (no second cache copy), and verify SHA-256."""

import hashlib
import json
import pathlib
import subprocess
import sys
import urllib.request

ROOT = pathlib.Path.home() / ".cache/ink-metal"
REPOS = {
    "target": ("thinkingmachines/Inkling-2-Mini", None),
    "draft": ("cambash23/Inkling-2-Mini-DFlash2-Global-L13", {"config.json", "model.safetensors"}),
    "draft-stock": ("incoai/Inkling-2-Mini-DFlash2", {"config.json", "model.safetensors"}),  # for tools/research
    "omlx": ("mlx-community/Inkling-2-Mini-oQ4e-mtp", None),
}


def main():
    for key in sys.argv[1:] or ["target", "draft"]:
        repo, only = REPOS[key]
        info = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/revision/main"))
        rev = info["sha"]
        tree = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/tree/{rev}"))
        for f in tree:
            name = f["path"]
            if f["type"] != "file" or name.startswith(".") or name == "README.md" or (only and name not in only):
                continue
            dst = ROOT / key / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not (dst.exists() and dst.stat().st_size == f["size"]):
                url = f"https://huggingface.co/{repo}/resolve/{rev}/{name}"
                subprocess.run(["curl", "-fL", "--retry", "8", "-C", "-", "-sS", "-o", str(dst), url], check=True)
            if "lfs" in f:
                with dst.open("rb") as h:
                    got = hashlib.file_digest(h, "sha256").hexdigest()
                if got != f["lfs"]["oid"]:
                    sys.exit(f"checksum mismatch: {dst}")
            print("ok", key, name, f["size"], flush=True)
        (ROOT / key / "REVISION").write_text(rev + "\n")


if __name__ == "__main__":
    main()
