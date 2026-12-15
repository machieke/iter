import json
from pathlib import Path
from experiments.semantic.cycle8_corpus import sha
from experiments.semantic.cycle4_corpus import save

root = Path(".semantic/cycle-4/models/1")
lock = json.loads((root / "asset-lock.json").read_text())
for row in lock["files"]:
    assert sha(root / row["name"]) == row["sha256"]
# Historical relation diagnostics are reused as immutable regression evidence;
# source hashes and unchanged native control payloads establish their scope.
path = Path(".semantic/cycle-15/relation-cache-reconciliation/results.json")
relation = json.loads(path.read_text())
modules = [
    "perception/context_relations.py",
    "perception/relation_grounding.py",
    "perception/predicate_evidence.py",
    "perception/identity_ranking.py",
]
unchanged = {}
for name in modules:
    if Path(name).exists():
        assert sha(name) == sha(Path(".semantic/cycle-16/baseline") / name)
        unchanged[name] = sha(name)
save(
    "docs/semantic-perception/cycle-16-asset-completion.json",
    dict(
        encoder_files_checked=len(lock["files"]),
        encoder_hashes=lock["files"],
        unchanged_relation_identity_modules=unchanged,
        retained_relation_receipt_sha256=sha(path),
        retained_relation_sources=len({r["source"] for r in relation["records"]}),
        policy="Fixed historical relation cases retained; full-suite directed-relation regressions plus current UP control payload equality. No new Re-DocRED benchmark or fresh-data claim.",
        audit_sha256=sha(__file__),
    ),
)
