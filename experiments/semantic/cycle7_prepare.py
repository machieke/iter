"""Pinned local observation model assets, never repository Python execution."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from .cycle4_corpus import save


def prepare(root=".semantic/cycle-7", models=None):
    root = Path(root)
    for model in models or ("biu-nlp/f-coref", "Qwen/Qwen3-0.6B"):
        metadata = json.loads(
            (
                root / "model-audit" / model.replace("/", "--") / "metadata.json"
            ).read_text()
        )
        directory = (
            root
            / ("highwidth-models" if "Embed-8B" in model else "observation-models")
            / model.replace("/", "--")
        )
        directory.mkdir(parents=True, exist_ok=True)
        lock = []
        for item in metadata["siblings"]:
            name = item["rfilename"]
            if "/" in name or not name.endswith(
                (".json", ".safetensors", ".txt", ".model", ".bin")
            ):
                continue
            if name.endswith(".bin") and model != "biu-nlp/f-coref":
                continue
            path = directory / name
            if not path.exists():
                temporary = path.with_suffix(path.suffix + ".download")
                subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--retry",
                        "2",
                        "--connect-timeout",
                        "15",
                        "--max-time",
                        "1800",
                        f"https://huggingface.co/{model}/resolve/{metadata['sha']}/{name}",
                        "-o",
                        str(temporary),
                    ],
                    check=True,
                )
                temporary.replace(path)
            with path.open("rb") as f:
                checksum = hashlib.file_digest(f, "sha256").hexdigest()
            expected = item.get("lfs", {}).get("sha256")
            if expected and checksum != expected:
                raise ValueError("Pinned model asset hash mismatch: " + name)
            lock.append(dict(name=name, sha256=checksum, bytes=path.stat().st_size))
            print(model, name, path.stat().st_size, flush=True)
        save(
            directory / "asset-lock.json",
            dict(model=model, revision=metadata["sha"], files=lock, remote_code=False),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", action="append")
    p.add_argument("--root", default=".semantic/cycle-7")
    a = p.parse_args()
    prepare(a.root, a.model)
