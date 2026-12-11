"""Commit-ready development selection; this module never opens final labels."""

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from .cycle4_corpus import save
from .cycle8_corpus import sha

ROOT = Path(".semantic/cycle-11")
DOCS = Path("docs/semantic-perception")


def run():
    out = DOCS / "cycle-11-selection.json"
    if out.exists():
        raise FileExistsError("Selection is immutable")
    chunks = json.loads((ROOT / "chunk-development/results.json").read_text())
    graph = json.loads((ROOT / "graph-development-2/results.json").read_text())
    relations = json.loads((ROOT / "relations-development/results.json").read_text())
    order = ["role", "hierarchical", "ranked", "syntactic"]
    span = max(
        order,
        key=lambda policy: (
            chunks["summary"][f"role-{policy}-64"]["metrics"]["exact"]["macro_f1"],
            chunks["summary"][f"component-{policy}-64"]["metrics"]["exact"]["macro_f1"],
            -order.index(policy),
        ),
    )
    base = graph["summary"]["baseline"]["metrics"]["coreference"]
    eligible = []
    for policy in ["strict", "balanced"]:
        m = graph["summary"][policy]["metrics"]["coreference"]
        if (
            m["micro_precision"] > base["micro_precision"]
            and m["micro_recall"] >= base["micro_recall"] - 0.02
        ):
            eligible.append(policy)
    identity = (
        max(
            eligible,
            key=lambda a: graph["summary"][a]["metrics"]["coreference"]["macro_f1"],
        )
        if eligible
        else "strict"
    )
    models = ["frozen-prototype", "frozen-linear", "simple-linear", "trigger-linear"]
    model = max(
        models,
        key=lambda m: relations["summary"]["gold-pairwise-" + m]["positive_macro_f1"],
    )
    alignment = {}
    controls = {}
    for suffix, direction in [("forward", "bge-to-mxbai"), ("reverse", "mxbai-to-bge")]:
        alignment[direction] = {}
        controls[direction] = {}
        for space, n in [("atom", 25000), ("relation", 50000)]:
            attempt = "-2" if n == 50000 and suffix == "reverse" else ""
            d = json.loads(
                (
                    ROOT / f"alignment-development-{n}-{suffix}{attempt}/results.json"
                ).read_text()
            )
            best = max(
                ["procrustes", "ridge", "spectral"],
                key=lambda m: d["results"][space + "-" + m]["mrr"],
            )
            control = max(
                ["identity", "procrustes", "ridge"],
                key=lambda m: d["results"][space + "-" + m]["mrr"],
            )
            alignment[direction][space] = dict(
                pairs=n,
                method=best,
                development_mrr=d["results"][space + "-" + best]["mrr"],
                fits=str(ROOT / f"alignment-{n}-{suffix}"),
            )
            controls[direction][space] = control
    source_paths = [
        *Path("perception").glob("*.py"),
        *Path("experiments/semantic").glob("*.py"),
        *Path("experiments/semantic").glob("*.pl"),
        Path("tools/semantic_atoms.py"),
        Path("utils.py"),
        Path("iter.metta"),
        Path("transformations/semantic.py"),
    ]
    sources = {str(p): sha(p) for p in sorted(source_paths) if p.is_file()}
    fitted = {
        str(p): sha(p)
        for p in sorted(ROOT.glob("alignment-*/**/*.npz"))
        if "development" not in str(p)
    }
    fitted.update(
        {str(p): sha(p) for p in sorted((ROOT / "relation-fits").glob("*.npz"))}
    )
    selection = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        implementation_revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        baseline="1098b17743a4d2c43808d3e31c5ec94d5fdb3e7a",
        span_selection=span,
        span_budget=64,
        span_rule="Development role-head F1 at 64; exact entity F1 tie-break; selected role per locked development receipt",
        identity_policy=identity,
        identity_constraint="PASS_DEVELOPMENT"
        if eligible
        else "FAIL_DEVELOPMENT: neither strict nor balanced improves precision with <=.02 recall loss; retain preregistered strict fallback",
        relation_model=model,
        relation_features=model.split("-")[0],
        relation_width={"frozen": 398, "simple": 256, "trigger": 338}[
            model.split("-")[0]
        ],
        relation_development_positive_f1={
            m: relations["summary"]["gold-pairwise-" + m]["positive_macro_f1"]
            for m in models
        },
        alignment=alignment,
        unconditioned_maps=controls,
        transfer_family=240,
        source_hashes=sources,
        fitted_hashes=fitted,
        data_locks={
            name: sha(DOCS / f"cycle-11-{name}-data-lock.json")
            for name in ["component", "role"]
        },
        encoder_lock=sha(DOCS / "cycle-11-encoder-lock.json"),
        development_receipts={
            str(p): sha(p)
            for p in [
                ROOT / "chunk-development/results.json",
                ROOT / "role-development-2/results.json",
                ROOT / "graph-development-2/results.json",
                ROOT / "relations-development/results.json",
                ROOT / "learned-coreference-development/results.json",
            ]
        },
        gates=dict(
            coref_f1_gain=0.05,
            coref_recall_loss=0.02,
            relation_coverage_gain=0.15,
            relation_f1_gain=0.05,
            late_chunking_margin=0.01,
            late_chunking_sources=24,
            transfer_margin=0.05,
            transfer_secondary_gain=0.03,
            anytime_cost_saving=0.25,
            anytime_quality_margin=0.01,
        ),
        experimental_defaults=False,
        permanent_promotion=False,
        final_labels_accessed=False,
    )
    save(out, selection)
    save(
        DOCS / "cycle-11-calibration-lock.json",
        dict(
            status="UNAVAILABLE",
            reason="No independent binary negatives or human scope/reliability labels; positive-unlabeled diagnostics cannot calibrate NONE/UNKNOWN",
            selected_probability_threshold=None,
            identity_policy=identity,
            raw_score_curves="Descriptive fixed thresholds only; no final tuning",
            permanent_identity_commit=False,
        ),
    )
    print(
        json.dumps(
            {
                k: selection[k]
                for k in [
                    "span_selection",
                    "identity_policy",
                    "identity_constraint",
                    "relation_model",
                    "alignment",
                ]
            }
        )
    )


if __name__ == "__main__":
    run()
