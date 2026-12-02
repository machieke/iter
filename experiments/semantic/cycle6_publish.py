"""Reconcile preregistered cells and preserved attempts after locked evaluation."""

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

from .cycle4_corpus import save
from .cycle6_audit import completion, resources
from .cycle6_corpus import sha
from .cycle6_lock import verify_final_locks


def reconcile(root):
    root = Path(root)
    verify_final_locks(root)
    public = Path("docs/semantic-perception")
    for name in (
        "component-metrics",
        "candidate-diagnostics",
        "fresh-inference",
        "fresh-refits",
        "fresh-corpus",
        "runtime",
        "pln-worker-regression",
        "pln-cycle-regression",
        "validation-receipt",
    ):
        if not (public / ("cycle-6-" + name + ".json")).exists():
            raise ValueError("Publication receipt missing: " + name)
    original = public / "cycle-6-planned-cells-preregistered.json"
    planned = public / "cycle-6-planned-cells.json"
    if not original.exists():
        shutil.copyfile(planned, original)
    registry = json.loads(original.read_text())
    selections = {
        name: json.loads((root / (name + "-selection.json")).read_text())
        for name in ("candidate", "primary", "alignment", "shortlist", "global-rerank")
    }
    required = [
        "primary",
        "alignment",
        "shortlist",
        "dialogue",
        "pln-quality",
        "wic",
        "anytime",
        "global-rerank",
    ]
    results = {
        name: json.loads((root / (name + "-results.json")).read_text())
        for name in required
    }
    maps = json.loads((root / "alignment-registry.json").read_text())
    inputs = completion(root)
    measured = resources(root)
    for cell in registry["cells"]:
        identifier = cell["id"]
        if cell["status"] != "PLANNED":
            continue
        parts = identifier.split("/")
        status, reason = "COMPLETED", None
        if parts[0] == "candidate":
            _, model, template, split = parts
            if (
                split == "final"
                and template != selections["candidate"]["models"][model]["template"]
            ):
                status, reason = (
                    "NOT_SELECTED",
                    "Development-selected template only enters final scoring",
                )
        elif parts[0] == "native":
            if inputs["native"][parts[1]]["missing"]:
                status, reason = (
                    "INCOMPLETE",
                    "Missing inputs retained in the intended-population denominator",
                )
        elif parts[0] == "transfer":
            _, direction, n, kind = parts
            key = "-".join((direction, n, kind))
            if key not in maps:
                chosen = selections["alignment"]["directions"][direction]
                status = (
                    "DEFERRED_DEVELOPMENT_CRITERION"
                    if not chosen["opens_50k"]
                    else "BLOCKED_RESOURCE"
                )
                reason = f"10k-minus-5k development MRR={chosen['pilot_10k_minus_5k']:.9g}; 50k admission requires >=.01"
            else:
                cell["map_sha256"] = maps[key]["sha256"]
                cell["map_reused"] = maps[key]["reused_map"]
                cell["evaluation_role"] = (
                    "Selected final map"
                    if key in results["alignment"]["directions"]
                    else "Development control or unselected map"
                )
        elif parts[0] == "retrieval-rerank" and parts[-1] == "global-exhaustive":
            status, reason = (
                "DEFERRED_RESOURCE",
                "Global exhaustive scoring over 27,025 definitions requires a separate tier; global top-K is reported separately",
            )
        elif identifier == "validation/paraphrase":
            status, reason = (
                "PARTIAL",
                "Carrier paraphrase diagnostic ran; genuine semantic paraphrase equivalence lacks independent annotation",
            )
        cell.update(status=status, reason=reason)
    additions = [
        dict(
            id="validation/pln-cyclic-independent-supports",
            status="COMPLETED",
            reason="Actual PeTTa, nine stages and 18 candidate comparisons; zero retained/rebuild truth drift",
        ),
        dict(
            id="primary/target-conditioned-bi-encoder",
            status="COMPLETED",
            reason="Qwen frozen final-token exact-occurrence carrier; fresh FEWS forwards",
        ),
        dict(
            id="natural-quality/lexical-WSD-PLN",
            status="BLOCKED_ANNOTATIONS",
            reason="Available natural PLN target is dialogue binding compatibility; lexical relation/scope gold unavailable",
        ),
        dict(
            id="natural-quality/semantic-unknown-PLN",
            status="BLOCKED_ANNOTATIONS",
            reason="Unsupported-binding rejection is measured separately and cannot establish FEWS missing-sense detection",
        ),
        dict(
            id="observations/learned-coreference",
            status="BLOCKED_ANNOTATIONS",
            reason="Local parser and unresolved alternatives ran; no independently validated coreference resolver/gold",
        ),
        dict(
            id="observations/production-extractor-coverage",
            status="COMPLETED",
            reason="Fixed 64-dialogue subset; slot-span coverage, not unrestricted span precision",
        ),
        dict(
            id="anytime/additional-evidence-acquisition",
            status="DEFERRED",
            reason="No acquisition service; risk-per-cost scheduling covers existing retrieval/scoring stages",
        ),
        dict(
            id="calibration/prototype-dispersion",
            status="NOT_IMPLEMENTED",
            reason="Candidate-score dispersion is included; independent prototype-geometric dispersion calibration is not evaluated",
        ),
        dict(
            id="dialogue/calibrated-ledger-posterior-quality",
            status="NOT_ESTABLISHED",
            reason="Natural state decisions use calibrated observation weights; structural 4:1 ledger fixtures do not establish posterior calibration",
        ),
    ]
    for model in range(3):
        additions.append(
            dict(
                id=f"transfer/identity/{model}",
                status="COMPLETED",
                reason="Compatible-space affine identity exactness; native retrieval positive control",
            )
        )
    for model, value in selections["global-rerank"]["models"].items():
        final = results["global-rerank"]["methods"][model]
        additions.append(
            dict(
                id="global-shortlist-rerank/" + model,
                status=final.get("status", "COMPLETED"),
                reason=value.get("reason"),
                retrieval_model=selections["global-rerank"]["retrieval_model"],
                k=selections["global-rerank"]["k"],
            )
        )
    registry["cells"].extend(additions)
    registry.update(
        stage="After locked final evaluation",
        status_counts=dict(Counter(c["status"] for c in registry["cells"])),
        status_semantics="COMPLETED means measured, never that a research gate passed",
    )
    save(planned, registry)
    repairs = json.loads((public / "cycle-6-repairs.json").read_text())
    failed_jobs = [
        {
            k: j.get(k)
            for k in (
                "name",
                "status",
                "exit_code",
                "failure",
                "revision",
                "log_sha256",
            )
        }
        for j in measured["jobs"]
        if j["status"] != "COMPLETED"
    ]
    failure = dict(
        execution_attempts=failed_jobs,
        preserved_repairs=repairs["attempts"],
        missing_or_partial_cells=[
            c
            for c in registry["cells"]
            if c["status"] not in {"COMPLETED", "NOT_SELECTED"}
        ],
        input_completion=inputs,
        research_gates=dict(
            candidate=results["primary"]["comparisons"],
            transfer={
                k: v["gate"] for k, v in results["alignment"]["directions"].items()
            },
            unknown={
                k: v["unknown_gate"] for k, v in results["primary"]["methods"].items()
            },
            grounding={
                k: v["grounding_gate"] for k, v in results["primary"]["methods"].items()
            },
            correction=results["dialogue"]["comparisons"],
            pln=results["pln-quality"]["comparisons"],
            native_precision={
                k: v["eligibility"] for k, v in results["primary"]["precision"].items()
            },
            transfer_precision={
                k: v["precision"]["ranking_eligibility"]
                for k, v in results["alignment"]["directions"].items()
            },
            lexical_shortlist={
                k: v["selected_recall_gate"]
                for k, v in results["shortlist"]["lexical"].items()
            },
            global_shortlist={
                k: v["selected_recall_gate"]
                for k, v in results["shortlist"]["global_retrieval"].items()
            },
        ),
        semantics="Execution failure, unavailable evidence and unsuccessful research gates are distinct; all original populations retained",
    )
    save(public / "cycle-6-failure-census.json", failure)
    save(public / "cycle-6-alignment-registry.json", maps)
    # Text-free trajectories contain IDs, slot hashes and correctness booleans only.
    for path in root.glob("correction-trajectories-*.json.gz"):
        shutil.copyfile(path, public / ("cycle-6-" + path.name))
    artifacts = {}
    for path in sorted(public.glob("cycle-6-*")):
        if path.name != "cycle-6-artifact-manifest.json" and path.is_file():
            artifacts[path.name] = dict(sha256=sha(path), bytes=path.stat().st_size)
    save(
        public / "cycle-6-artifact-manifest.json",
        dict(artifacts=artifacts, raw_text_weights_and_large_caches_published=False),
    )
    print(json.dumps(registry["status_counts"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-6")
    reconcile(p.parse_args().root)
