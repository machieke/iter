"""Explicit pinned downloads for Cycle 4; no imports or execution from model repos."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def prepare(root, indices):
    root = Path(root)
    specs = json.loads(Path(__file__).with_name("cycle4-models.json").read_text())
    for index in indices:
        spec = specs[index]
        if spec["remote_code_required"]:
            raise ValueError("Remote model implementation has not been reviewed")
        directory = root / "models" / str(index)
        directory.mkdir(parents=True, exist_ok=True)
        lock = []
        for item in spec["files"]:
            name, expected = item["name"], item["sha256"]
            if name == "pytorch_model.bin" and any(
                f["name"].endswith(".safetensors") for f in spec["files"]
            ):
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
                        f"https://huggingface.co/{spec['model_id']}/resolve/{spec['revision']}/{name}",
                        "-o",
                        str(temporary),
                    ],
                    check=True,
                )
                with temporary.open("rb") as handle:
                    actual = hashlib.file_digest(handle, "sha256").hexdigest()
                if expected and actual != expected:
                    raise ValueError("Downloaded hash mismatch: " + name)
                temporary.replace(path)
            with path.open("rb") as handle:
                actual = hashlib.file_digest(handle, "sha256").hexdigest()
            if expected and actual != expected:
                raise ValueError("Local hash mismatch: " + name)
            lock.append({"name": name, "sha256": actual, "bytes": path.stat().st_size})
            print(index, name, path.stat().st_size, flush=True)
        (directory / "asset-lock.json").write_text(
            json.dumps({"spec": spec, "files": lock}, indent=2) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".semantic/cycle-4")
    parser.add_argument("--models", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--allow-downloads", action="store_true", required=True)
    args = parser.parse_args()
    prepare(args.root, args.models)
