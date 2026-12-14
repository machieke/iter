"""Frozen selected refits, explicit fresh inference and corpus hash reconstruction."""

import argparse
import json
from pathlib import Path
import numpy as np
from perception.role_evidence import RoleScorer
from perception.relation_evidence import fit
from perception.context_relations import RelationScorer
from perception.lazy_encoder import LazyContextEncoder
from perception.late_chunking import ContextEncoder
from perception.atom_lattice import occurrence
from perception.contracts import Message
from .cycle14_common import ROOT
from .cycle14_corpus import build
from .cycle4_corpus import save
from .cycle8_corpus import sha


def run(output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    lock = json.loads(
        Path("docs/semantic-perception/cycle-14-selection.json").read_text()
    )
    results = []
    data = np.load(ROOT / "role-train-encoding/features.npz")["x"]
    labels = json.loads((ROOT / "role-train-encoding/labels.json").read_text())
    role = RoleScorer.load(ROOT / "role-fits" / f"{lock['role']['model']}.npz")
    x = data if role.contextual else data[:, :60]
    refit = RoleScorer.fit(
        x,
        labels["labels"],
        labels["groups"],
        role.contextual,
        role.regularization,
        role.seed,
    )
    drift = max(
        float(np.max(np.abs(getattr(role, k) - getattr(refit, k))))
        for k in ["mean", "scale", "weight", "attach_weight"]
    )
    assert drift <= 1e-10
    results.append(
        dict(kind="role selected refit", drift=drift, features=len(role.mean))
    )
    old = Path(".semantic/cycle-13/relation-fits")
    x = np.load(old / "training-features.npz")["x"]
    meta = json.loads((old / "training-labels.json").read_text())
    name = lock["relation"]["model"]
    regularization = int(name.split("-")[1])
    refit = fit(x, meta["labels"], meta["sources"], regularization, 0)
    model = RelationScorer.load(ROOT / "relation-fits" / f"{name}.npz")
    drift = max(
        float(np.max(np.abs(getattr(model, k) - getattr(refit, k))))
        for k in ["mean", "scale", "weight"]
    )
    assert drift <= 1e-10
    results.append(
        dict(kind="relation selected refit", drift=drift, features=len(model.mean))
    )
    build(out / "corpus")
    hashes = {}
    for dataset in ["component", "role"]:
        data_lock = json.loads((ROOT / f"{dataset}-data-lock.json").read_text())
        for name, expected in data_lock["artifacts"].items():
            path = out / "corpus" / name
            sealed = path.stat().st_mode & 0o777 == 0
            if sealed:
                path.chmod(0o600)
            try:
                actual = sha(path)
            finally:
                if sealed:
                    path.chmod(0)
            assert actual == expected, (name, actual, expected)
            hashes[name] = actual
    save(
        out / "numerical-results.json",
        dict(
            status="PASS",
            refits=results,
            corpus_hashes=hashes,
            scope="Fresh source checkout, reused pinned environment/assets and exact compatible cached training features, not an independent installation",
        ),
    )


def neural(output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    enc = LazyContextEncoder(
        ".semantic/cycle-4/models/1", out / "views", ROOT, verification=True
    )
    text = "Zoë repaired the red Jaguar beside the garage. The engine overheated."
    msg = Message("verification", "fixture", "alice", "0", text, "verification", {})
    rows = [
        occurrence(msg, [[0, 3]]),
        occurrence(msg, [[text.index("Jaguar"), text.index("Jaguar") + 6]]),
    ]
    a, cost = enc.encode(text, rows)
    b, hit = enc.encode(text, rows)
    assert hit["forward_calls"] == 0
    enc.contexts.clear()
    c, fresh = enc.encode(text, rows)
    drift = max(float(np.max(np.abs(a[k] - c[k]))) for k in a)
    assert drift <= 1e-10
    reference = ContextEncoder(
        ".semantic/cycle-4/models/1", out / "reference", ROOT, verification=True
    )
    reference.model, reference.tokenizer = enc.model, enc.tokenizer
    d, rc = reference.encode(text, rows)
    parity = max(float(np.max(np.abs(a[k] - d[k]))) for k in a)
    assert parity <= 1e-10
    ids = enc.tokenizer(text, add_special_tokens=True)["input_ids"]
    solo = enc.forward([ids])[0]
    right = enc.forward([ids], pad_to=len(ids) + 12)[0]
    left = enc.forward([ids], pad_to=len(ids) + 12, left_padding=True)[0]
    padding = max(
        float(np.max(np.abs(solo - right))), float(np.max(np.abs(solo - left)))
    )
    assert padding <= 1e-5
    save(
        out / "results.json",
        dict(
            status="PASS",
            fresh_evicted_max_abs=drift,
            lazy_prefix_parity_max_abs=parity,
            padding_max_abs=padding,
            first=cost,
            reuse=hit,
            fresh=fresh,
            reference=rc,
            forwards=enc.forward_calls + reference.forward_calls,
            tokens=enc.tokens + reference.tokens,
            context_cache_bytes=enc.token_cache_bytes,
            source_token_bound=enc.max_source_tokens,
            representation=enc.contracts["mean-prefix"].identity,
            scope="Fresh process and cache-disabled forwards; cached reuse then explicit token eviction/re-encoding; pinned Late Chunking and float64 pooling; OS cache uncontrolled. No isolated encoding sweep.",
        ),
    )


def stability(output):
    name = json.loads(
        Path("docs/semantic-perception/cycle-14-role-development.json").read_text()
    )["model"]
    x = np.load(ROOT / "role-development-encoding/features.npz")["x"]
    meta = json.loads((ROOT / "role-development-encoding/labels.json").read_text())
    records = []
    for seed in range(3):
        n = name.rsplit("-", 1)[0] + "-" + str(seed)
        model = RoleScorer.load(ROOT / "role-fits" / f"{n}.npz")
        pred = model.predict(x if model.contextual else x[:, :60])
        positive = sum(bool(v) for v in meta["labels"])
        records.append(
            dict(
                model=n,
                annotated_candidate_pairs=len(pred),
                positive_pairs=positive,
                attachment_correct=sum(
                    (a > 0) == bool(t) for (_, a, _), t in zip(pred, meta["labels"])
                ),
                conditional_role_correct=sum(
                    label in t for (label, _, _), t in zip(pred, meta["labels"]) if t
                ),
                positive_attachment_recall=sum(
                    a > 0 for (_, a, _), t in zip(pred, meta["labels"]) if t
                )
                / max(1, positive),
            )
        )
    save(
        output,
        dict(
            records=records,
            scope="Conditional development stability on annotated predicate domains; not automatic trigger or native end-to-end quality. Seeds1/2 never select the primary.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode", choices=["numerical", "neural", "stability"], required=True
    )
    p.add_argument("--output", required=True)
    a = p.parse_args()
    {"numerical": run, "neural": neural, "stability": stability}[a.mode](a.output)
