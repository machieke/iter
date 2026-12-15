import json, subprocess, sys, importlib.metadata
from pathlib import Path
from experiments.semantic.cycle8_corpus import sha
from experiments.semantic.cycle4_corpus import save

parser = json.loads(Path(".semantic/cycle-8/parser-lock.json").read_text())
for row in parser["files"]:
    assert sha(Path(parser["path"]) / row["path"]) == row["sha256"]
modelroot = Path(".semantic/cycle-4/models/1")
model = json.loads((modelroot / "asset-lock.json").read_text())
checks = []
# Encoder file hashes are pinned in the recorded spec and verified directly.
for row in model["spec"]["files"]:
    path = modelroot / row["name"]
    if row.get("sha256"):
        assert sha(path) == row["sha256"]
        checks.append(dict(file=row["name"], sha256=row["sha256"]))
runtime = Path("/tmp/iter-cycle5-petta-clean-akvg6w11")
record = dict(
    python=sys.version.split()[0],
    packages={
        n: importlib.metadata.version(n)
        for n in ["numpy", "torch", "transformers", "spacy", "en-core-web-sm", "pytest"]
    },
    parser_lock_sha256=sha(".semantic/cycle-8/parser-lock.json"),
    parser_files_checked=len(parser["files"]),
    parser_license=parser["license"],
    parser_model=parser["model"],
    parser_version=parser["version"],
    encoder_asset_lock_sha256=sha(modelroot / "asset-lock.json"),
    encoder_files_checked=checks,
    encoder_license=model["spec"]["license"],
    petta_revision=subprocess.check_output(
        ["git", "-C", str(runtime), "rev-parse", "HEAD"], text=True
    ).strip(),
    reused_installation=True,
    independent_installation=False,
    audit_sha256=sha(__file__),
)
save("docs/semantic-perception/cycle-16-environment.json", record)
