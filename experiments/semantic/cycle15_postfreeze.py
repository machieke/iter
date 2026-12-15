"""Read-only supplemental verification; never changes frozen semantic estimates."""

import argparse
import json
from pathlib import Path
import numpy as np
from perception.atomspace import AtomSpace, canonical
from perception.role_evidence import RoleScorer
from experiments.semantic.cycle15_common import ROOT, OLD, PUBLIC
from experiments.semantic.cycle14_runtime import RUNTIME
from experiments.semantic.cycle4_corpus import save
from experiments.semantic.cycle8_corpus import sha
from experiments.semantic.cycle15_runtime import derivation_withdrawn


def selected_refit(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    lock = json.loads((PUBLIC / "cycle-15-selection.json").read_text())
    assert lock["selected"] == "context-10-0/independent"
    profile = json.loads(Path(lock["selected_profile"]).read_text())
    path = Path(profile["artifacts"]["role"]["path"])
    assert sha(path) == profile["artifacts"]["role"]["sha256"]
    matrix = OLD / "role-train-encoding/features.npz"
    labels = OLD / "role-train-encoding/labels.json"
    x = np.load(matrix)["x"]
    meta = json.loads(labels.read_text())
    model = RoleScorer.load(path)
    refit = RoleScorer.fit(
        x,
        meta["labels"],
        meta["groups"],
        model.contextual,
        model.regularization,
        model.seed,
    )
    drift = max(
        float(np.max(np.abs(getattr(model, k) - getattr(refit, k))))
        for k in ["mean", "scale", "weight", "attach_weight"]
    )
    z = np.c_[np.ones(min(128, len(x))), (x[:128] - model.mean) / model.scale]
    raw = max(
        float(np.max(np.abs(z @ getattr(model, k) - z @ getattr(refit, k))))
        for k in ["weight", "attach_weight"]
    )
    assert max(drift, raw) <= 1e-10
    import perception.role_evidence as implementation

    assert (
        sha(implementation.__file__)
        == lock["source_hashes"]["perception/role_evidence.py"]
    )
    save(
        output / "results.json",
        dict(
            status="PASS",
            profile_id=lock["profile_id"],
            model_sha256=sha(path),
            feature_sha256=sha(matrix),
            labels_sha256=sha(labels),
            rows=len(x),
            source_groups=len(set(meta["groups"])),
            dimensions=len(model.mean),
            parameter_max_abs=drift,
            raw_score_max_abs=raw,
            implementation_path=implementation.__file__,
            implementation_sha256=sha(implementation.__file__),
            audit_source_sha256=sha(__file__),
            scope="Supplemental refit of the retained Cycle14 profile, using its original entity-candidate training rows. New-width refits were already verified separately; no refit replaces frozen weights.",
        ),
    )


def correction(output):
    records = []
    for folder in ["structured-reference-preflight", "structured-selected-recovery"]:
        root = ROOT / folder
        result = json.loads((root / "results.json").read_text())
        case = next(
            r for r in result["records"] if r["case"] == "authorized-correction"
        )
        with AtomSpace(root / "native", RUNTIME) as space:
            before = canonical(space.atoms())
            supports = [a for a in space.atoms("Support") if a[3] == "correction-old"]
            evidence = {
                a[1] for a in space.atoms("Evidence") if a[2] == "correction-old"
            }
            active = {a[1] for a in space.atoms("Active")}
            premise_sources = {a[4] for a in supports}
            old = case["pln_before"]["result"]
            new = case["pln_after"]["result"]
            linked = bool(premise_sources.intersection(old["stamps"]))
            passed = (
                old["premises"] > 0
                and linked
                and new["premises"] == 0
                and new["answer"] == "()"
                and not new["stamps"]
                and bool(evidence)
                and not evidence.intersection(active)
                and case["unrelated_preserved"]
                and case["history_preserved"]
            )
            assert derivation_withdrawn(old, new, premise_sources)
            assert not derivation_withdrawn(old, new, evidence)
            assert not derivation_withdrawn(old, old, premise_sources)
            assert before == canonical(space.atoms())
            assert passed
        records.append(
            dict(
                attempt=folder,
                original_case_passed=case["passed"],
                corrected_dependency_check=passed,
                evidence_ids=sorted(evidence),
                native_support_source_groups=sorted(premise_sources),
                before_premises=old["premises"],
                after_premises=new["premises"],
                before_stamps=old["stamps"],
                after_stamps=new["stamps"],
                original_results_sha256=sha(root / "results.json"),
                native_unchanged=True,
            )
        )
    save(
        output,
        dict(
            status="PASS",
            records=records,
            audit_source_sha256=sha(__file__),
            amendment="The frozen fixture compared Evidence IDs directly with PLN provenance stamps. Native Support joins those IDs to source-observation groups; PLN correctly stamps the groups. This read-only audit follows the native join and preserves the original failing receipt. It changes no answer, component score, model, selected profile, or overall failed structured-answer gate.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["selected-refit", "correction"], required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    (selected_refit if a.mode == "selected-refit" else correction)(a.output)
