"""Download and verify the preregistered public model files; no remote code."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def prepare(root):
    root = Path(root)
    specs = json.loads(Path(__file__).with_name("cycle3-models.json").read_text())
    for i, spec in enumerate(specs):
        directory = root / "models" / str(i)
        directory.mkdir(parents=True, exist_ok=True)
        for name, expected in spec["file_sha256"].items():
            path = directory / name
            if not path.exists():
                temporary = path.with_suffix(path.suffix + ".tmp")
                subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--retry",
                        "2",
                        "--connect-timeout",
                        "15",
                        "--max-time",
                        "900",
                        f"https://huggingface.co/{spec['model_id']}/resolve/{spec['revision']}/{name}",
                        "-o",
                        str(temporary),
                    ],
                    check=True,
                )
                if (
                    hashlib.file_digest(temporary.open("rb"), "sha256").hexdigest()
                    != expected
                ):
                    raise ValueError("Downloaded model file hash mismatch: " + name)
                temporary.replace(path)
            if hashlib.file_digest(path.open("rb"), "sha256").hexdigest() != expected:
                raise ValueError("Local model file hash mismatch: " + str(path))
        spec["local_path"] = str(directory)
        print("Verified", spec["model_id"], spec["revision"], flush=True)
    (root / "model-lock.json").write_text(json.dumps(specs, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".semantic/cycle-3")
    parser.add_argument("--allow-downloads", action="store_true", required=True)
    args = parser.parse_args()
    prepare(args.root)
