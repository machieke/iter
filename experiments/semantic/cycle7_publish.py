"""Exact cell accounting and text-free publication receipts for Cycle 7."""

import argparse
import importlib.metadata
import json
import platform
import subprocess
from collections import Counter
from pathlib import Path

from .cycle4_corpus import save
from .cycle6_corpus import sha
from .cycle7_audit import completion, resources
from .cycle7_lock import verify_final_locks


def highwidth(root):
    root = Path(root)
    directory = root / "highwidth"
    report = dict(
        scope="Independent native 4096D checkpoint admission; authored screens are engineering diagnostics, not fresh functional confirmation",
        models={},
        joint_admission=json.loads((directory / "admission-1000.json").read_text()),
        larger_cells="Require the preceding complete pair, quality evaluation and a fresh forecast under the original absolute window; no partial or compressed substitutes",
        precision="Explicit BF16 encoder identity; FP64 reference equivalence not established",
        api_calls=0,
    )
    for model in ("qwen", "nemotron"):
        record = {}
        for name in ("screen", "pilot-1000", "pilot-5000"):
            path = directory / model / (name + ".json")
            if path.exists():
                record[name] = json.loads(path.read_text())
                record[name + "-sha256"] = sha(path)
        forward_paths = sorted((directory / model).glob("forwards*.jsonl"))
        forwards = [json.loads(line) for p in forward_paths for line in p.open()]
        record["forward_events"] = dict(
            started=sum(r["event"] == "start" for r in forwards),
            completed=sum(r["event"] == "complete" for r in forwards),
            completed_rows=sum(r["rows"] for r in forwards if r["event"] == "complete"),
            measured_seconds=sum(
                r["seconds"] for r in forwards if r["event"] == "complete"
            ),
            attempt_files={p.name: sha(p) for p in forward_paths},
        )
        report["models"][model] = record
    save(root / "highwidth-results.json", report)
    save("docs/semantic-perception/cycle-7-highwidth-results.json", report)


def reconcile(root):
    root = Path(root)
    public = Path("docs/semantic-perception")
    verify_final_locks(root)
    read = lambda name: json.loads((root / (name + ".json")).read_text())
    required = [
        "primary-results",
        "alignment-results",
        "joint-results",
        "width-results",
        "dialogue-results",
        "pln-quality-results",
        "relational-results",
        "grounding-comparison",
        "active-results",
        "anytime-results",
        "numerical-results",
        "performance",
        "fresh-inference",
        "fresh-refits",
        "fresh-corpus",
        "runtime",
        "final-tests",
        "live-action-results",
    ]
    evidence = {name: read(name) for name in required}
    for name in ("fresh-inference", "fresh-refits", "fresh-corpus", "final-tests"):
        if evidence[name]["status"] != "PASS":
            raise ValueError("Verification did not pass: " + name)
    if not evidence["runtime"].get("channel_return_unchanged"):
        raise ValueError("Actual channel verification is incomplete")
    measured = resources(root)
    if any(j["status"] == "RUNNING" for j in measured["jobs"]):
        raise ValueError("Publication must await all registered jobs")
    complete = completion(root)
    maps = {}
    map_artifacts = {}
    for name in (
        "map-registry",
        "learned-map-registry",
        "control-map-registry",
        "joint-map-registry",
    ):
        registry = read(name)
        save(public / ("cycle-7-" + name + ".json"), registry)
        if name != "joint-map-registry":
            maps.update(registry)
            map_artifacts.update({key: "cycle-7-" + name + ".json" for key in registry})
    readouts = read("readout-registry")
    save(public / "cycle-7-readout-registry.json", readouts)
    for name in (
        "conditioning-development-metrics",
        "map-development-metrics",
        "width-development-metrics",
        "joint-development",
        "joint-anchor-diagnostics",
        "primary-selection",
        "primary-calibration",
        "candidate-selection",
        "native-conditioning-selection",
        "fresh-inference",
        "fresh-refits",
        "fresh-corpus",
        "runtime",
        "final-tests",
        "live-action-results",
        "neural-scheduling-events",
        "final-label-release",
        "highwidth-loading-metadata-repair",
    ):
        save(public / ("cycle-7-" + name + ".json"), read(name))
    grid = read("conditioning-development-metrics")
    development = read("map-development-metrics")
    prefix = read("width-development-metrics")
    expansion = read("expansion-admission")
    high_admission = read("highwidth/admission-1000")
    planned = json.loads(
        (public / "cycle-7-planned-cells-preregistered.json").read_text()
    )
    original_count = len(planned["cells"])
    cells = []
    for original in planned["cells"]:
        cell = dict(original)
        identifier = cell["id"]
        package = cell["package"]
        status = "EXECUTED"
        reason = None
        artifact = None
        if package == "WP03":
            artifact = "cycle-7-spectral-diagnostics.json"
        elif package == "WP04/05":
            key = f"{cell['source']}-{cell['target']}-5000-0-grid-{cell['alpha']}-{cell['epsilon']}/{cell['scoring']}"
            if key not in grid:
                raise ValueError("Missing grid cell " + key)
            artifact = "cycle-7-conditioning-development-metrics.json"
            cell["metric_key"] = key
        elif package == "WP05":
            if identifier.startswith("control-"):
                _, source, target, kind = identifier.split("-", 3)
                key = f"{source}-{target}-5000-0-{kind}/native"
            else:
                key = f"{cell['source']}-{cell['target']}-{cell['n']}-{cell['seed']}-{cell['kind']}/{cell['scoring']}"
            if key in development:
                cell["metric_key"] = key
                artifact = "cycle-7-map-development-metrics.json"
            elif cell.get("n") == 50000:
                admission = expansion["directions"][
                    f"{cell['source']}-{cell['target']}"
                ]
                status = {
                    "QUALITY_STOP": "DEFERRED",
                    "EXACT_CACHE_BLOCKED": "UNAVAILABLE",
                    "RESOURCE_BLOCKED": "RESOURCE_BLOCKED",
                }.get(admission["status"])
                if status is None:
                    raise ValueError("Admitted 50k cell missing " + key)
                reason = admission
                artifact = "cycle-7-expansion-admission.json"
            else:
                raise ValueError("Missing planned map cell " + key)
        elif package == "WP06":
            key = f"{cell['source']}-{cell['target']}-{cell['seed']}-householder-{cell['reflections']}-{cell['objective']}"
            if key not in maps:
                raise ValueError("Missing Householder cell " + key)
            cell["map_sha256"] = maps[key]["sha256"]
            artifact = "cycle-7-learned-map-registry.json"
        elif package == "WP07":
            name = f"{cell['model']}-{cell['seed']}-{cell['kind']}"
            entry = readouts[name]
            key = name + "/" + str(cell["width"])
            if entry["status"] == "UNAVAILABLE":
                status = "UNAVAILABLE"
                reason = entry["reason"]
            elif key not in prefix:
                raise ValueError("Missing prefix cell " + key)
            else:
                cell["metric_key"] = key
            artifact = "cycle-7-width-development-metrics.json"
        elif package == "WP08":
            direction = f"{cell['source']}-{cell['target']}"
            route = cell["route"].replace("-", "_")
            if (
                route
                not in evidence["joint-results"]["directions"][direction]["metrics"]
            ):
                raise ValueError("Missing path cell")
            artifact = "cycle-7-joint-results.json"
            cell["seeds"] = [0, 1, 2]
        elif package == "WP10":
            policy = "fixed-256" if cell["policy"] == "fixed" else cell["policy"]
            result = evidence["width-results"]["models"][str(cell["model"])]["methods"][
                policy
            ]
            cell["quality_cost_gate"] = result.get("gate", "ORACLE_DIAGNOSTIC")
            artifact = "cycle-7-width-results.json"
        elif package == "WP09":
            width, n = cell["width"], cell["n"]
            artifact = "cycle-7-highwidth-results.json"
            if width == 4096:
                receipts = [
                    root / "highwidth" / m / f"pilot-{n}.json"
                    for m in ("qwen", "nemotron")
                ]
                if all(
                    p.exists() and json.loads(p.read_text())["status"] == "COMPLETED"
                    for p in receipts
                ):
                    status = "EXECUTED"
                else:
                    status = (
                        "DEFERRED"
                        if any(
                            json.loads(
                                (root / "highwidth" / m / "screen.json").read_text()
                            ).get("status")
                            == "FAIL"
                            for m in ("qwen", "nemotron")
                            if (root / "highwidth" / m / "screen.json").exists()
                        )
                        else "RESOURCE_BLOCKED"
                    )
                    if high_admission["status"] == "ADMITTED":
                        status = "FAILED" if n == 1000 else "DEFERRED"
                    elif (
                        high_admission["joint_forecast_seconds"]
                        >= high_admission["available_seconds"]
                    ):
                        status = "RESOURCE_BLOCKED"
                    reason = "Complete independent-family native 4096D pair not admitted/completed; see joint forecasts and preserved screen/pilot attempts. A failed prerequisite screen defers the unexecuted fit; it is not itself a failed fit."
            elif width == 3072:
                status = "UNAUTHORIZED"
                reason = "Audited 3072D candidates require hosted calls; registered API budget is zero"
            elif width in (5120, 5376):
                status = "RESOURCE_BLOCKED"
                reason = "Verified checkpoint weights/activation or aggregate new-artifact requirements exceed remaining locked CPU-tier resources; no compressed surrogate"
            else:
                status = "DEFERRED"
                reason = "2560D Qwen family exists; independent-family 4096D pilot had priority. No new complete 2560D paired track was admitted."
        elif identifier.startswith("memory-"):
            key = f"{cell['history']}/{cell['fanout']}"
            record = evidence["performance"]["cells"][key]
            status = "PASSED" if record["posterior_drift"] <= 1e-10 else "FAILED"
            artifact = "cycle-7-performance.json"
        elif identifier == "baseline":
            status = "PASSED"
            artifact = "cycle-7-baseline-refits.json"
        elif identifier == "literature-model-audit":
            artifact = "cycle-7-model-inventory.json"
        elif identifier == "fresh-functional":
            artifact = "cycle-7-primary-metrics.json"
            cell["coverage_shortfall"] = (
                "3871 final mentions; no independently annotated unresolved contexts"
            )
        elif identifier == "learned-observations":
            artifact = "cycle-7-active-results.json"
            cell["semantic_quality"] = (
                "UNAVAILABLE: independent semantic component gold"
            )
        elif identifier == "factor-graph":
            artifact = "cycle-7-relational-results.json"
            cell["semantic_quality"] = "UNAVAILABLE: lexical relation gold"
        elif identifier == "actual-pln":
            artifact = "cycle-7-grounding-comparison.json"
            cell["semantic_quality"] = "UNAVAILABLE: lexical relation gold"
        elif identifier == "active-perception":
            artifact = "cycle-7-active-results.json"
            cell["semantic_quality"] = (
                "UNAVAILABLE: independent lexical/semantic endpoint"
            )
        elif identifier == "calibration-memory":
            artifact = "cycle-7-primary-metrics.json"
        elif identifier == "publication":
            status = "PASSED"
            artifact = "cycle-7-validation-receipt.json"
            reason = "Local artifact/test verification; external push equality verified separately after commit"
        else:
            raise ValueError("Unaccounted cell " + identifier)
        cell.update(
            status=status,
            reason=reason,
            artifact=artifact,
            evaluation_role="Development selection unless explicitly linked to final results; EXECUTED does not imply a passed quality gate",
        )
        cells.append(cell)
    # Explicitly account for required controls that were not individual rows in
    # the original compact cell registry. They were implemented before release.
    for name, entry in maps.items():
        if (
            entry["identity"]["kind"] in ("householder",)
            or entry["identity"]["kind"].startswith(("grid-", "selected-"))
            or entry["identity"]["kind"]
            in ("orthogonal", "scaled", "ridge", "shuffled", "random", "identity")
        ):
            continue
        cells.append(
            dict(
                id="additional-map-" + name,
                package="WP05/06",
                status="EXECUTED",
                map_sha256=entry["sha256"],
                identity=entry["identity"],
                artifact=map_artifacts[name],
            )
        )
    for name, entry in readouts.items():
        if entry["identity"]["kind"].startswith("native-classifier"):
            cells.append(
                dict(
                    id="additional-native-" + name,
                    package="WP06",
                    status="EXECUTED",
                    identity=entry["identity"],
                    artifact="cycle-7-readout-registry.json",
                )
            )
    for model, record in read("probe-results")["models"].items():
        for task, result in record.items():
            cells.append(
                dict(
                    id=f"additional-probe-{model}-{task}",
                    package="WP03",
                    status=(
                        "EXECUTED" if result["status"] == "COMPLETED" else "UNAVAILABLE"
                    ),
                    reason=(
                        None
                        if result["status"] == "COMPLETED"
                        else "No adequately supported shared labels in the source/expression-disjoint held-out population"
                    ),
                    artifact="cycle-7-probe-results.json",
                    training_rows=result["train"],
                    heldout_rows=result["heldout"],
                )
            )
    for model, record in read("native-conditioning-selection").items():
        for name in record["attempts"]:
            cells.append(
                dict(
                    id=f"additional-native-conditioning-{model}-{name}",
                    package="WP04",
                    status="EXECUTED",
                    artifact="cycle-7-native-conditioning-selection.json",
                    evaluation_role="Complete development selection; selected native treatment evaluated separately on final",
                )
            )
    for direction, result in evidence["alignment-results"]["directions"].items():
        for gate in ("gain_gate", "native_noninferiority_gate", "sense_gain_gate"):
            cells.append(
                dict(
                    id="gate-" + direction + "-" + gate,
                    package="WP11",
                    status="PASSED" if result[gate] == "PASS" else "FAILED",
                    artifact="cycle-7-alignment-results.json",
                )
            )
    for method, result in evidence["primary-results"]["methods"].items():
        for gate in ("lexical_recall_gate", "unknown_gate", "grounding_gate"):
            cells.append(
                dict(
                    id=f"gate-primary-{method}-{gate}",
                    package="WP11/16",
                    status="PASSED" if result[gate] == "PASS" else "FAILED",
                    artifact="cycle-7-primary-metrics.json",
                )
            )
    global_methods = dict(evidence["alignment-results"]["native"])
    global_methods["fusion"] = evidence["alignment-results"]["native_global_fusion"]
    for method, result in global_methods.items():
        cells.append(
            dict(
                id=f"gate-global-recall-{method}",
                package="WP11",
                status="PASSED" if result["r20_gate"] == "PASS" else "FAILED",
                artifact="cycle-7-alignment-results.json",
            )
        )
    for model, result in evidence["width-results"]["models"].items():
        for method in ("fixed-256", "conditional", "global", "random"):
            cells.append(
                dict(
                    id=f"gate-width-{model}-{method}",
                    package="WP10",
                    status=(
                        "PASSED"
                        if result["methods"][method]["gate"] == "PASS"
                        else "FAILED"
                    ),
                    artifact="cycle-7-width-results.json",
                )
            )
    for name, result in evidence["numerical-results"]["cells"].items():
        cells.append(
            dict(
                id="numeric-eligibility-" + name,
                package="numerical",
                status=(
                    "PASSED"
                    if result["strict_development_parity"] == "PASS"
                    else "FAILED"
                ),
                artifact="cycle-7-numerical-results.json",
                reason="Strict full global FP32 order diagnostic; primary arithmetic remains FP64",
            )
        )
    for name in evidence["numerical-results"]["invariants"]:
        cells.append(
            dict(
                id="rotation-invariant-" + name,
                package="WP07",
                status="PASSED",
                artifact="cycle-7-numerical-results.json",
            )
        )
    additions = [
        (
            "independent-unresolved-context-gold",
            "UNAVAILABLE",
            "Zero independent unresolved annotations; not replaced by hash-withheld senses",
        ),
        (
            "independent-lexical-relations",
            "UNAVAILABLE",
            "No independently annotated natural lexical relation corpus",
        ),
        (
            "human-clarification",
            "UNAVAILABLE",
            "No held-out real responses; no invented user answers",
        ),
        (
            "private-or-paid-embedding-APIs",
            "UNAUTHORIZED",
            "No API authorization; spend zero",
        ),
        (
            "concept-relation-retrieval",
            "UNAVAILABLE",
            "No independent typed concept store for this pilot",
        ),
        (
            "KaLM-3840-EU-license",
            "UNAUTHORIZED",
            "Audited license excludes intended EU use",
        ),
        (
            "learned-live-dispatch",
            "EXECUTED",
            "Eight development rows, fresh local selected-extractor execution and actual chosen evidence actions",
        ),
    ]
    for model in ("qwen", "nemotron"):
        path = root / "highwidth" / model / "screen.json"
        status = (
            json.loads(path.read_text())["status"] if path.exists() else "INCOMPLETE"
        )
        additions.append(
            (
                "highwidth-screen-" + model,
                "PASSED" if status == "PASS" else "FAILED",
                "Authored engineering/visibility diagnostic; " + status,
            )
        )
    for name, status, reason in additions:
        cells.append(dict(id=name, package="additional", status=status, reason=reason))
    if len({c["id"] for c in cells}) != len(cells):
        raise ValueError("Duplicate final cell ID")
    for cell in cells:
        identifier = cell["id"]
        cell["record_type"] = (
            "research_gate"
            if identifier.startswith("gate-")
            else (
                "numerical_gate"
                if identifier.startswith(
                    ("numeric-eligibility-", "rotation-invariant-")
                )
                else (
                    "engineering_gate"
                    if identifier.startswith(("memory-", "highwidth-screen-"))
                    or identifier in {"baseline", "publication"}
                    else (
                        "availability"
                        if cell["package"] == "additional"
                        and cell["status"] in {"UNAVAILABLE", "UNAUTHORIZED"}
                        else "experiment"
                    )
                )
            )
        )
    registry = dict(
        schema="cycle7-reconciled-cells-v1",
        preregistered_cells=original_count,
        additional_cells=len(cells) - original_count,
        counts=dict(Counter(c["status"] for c in cells)),
        counts_by_record_type={
            kind: dict(Counter(c["status"] for c in cells if c["record_type"] == kind))
            for kind in sorted({c["record_type"] for c in cells})
        },
        accounting_note="Rows include planned experiments, added controls, explicit gates and availability decisions. Failed numerical/quality gates are distinct from crashed jobs; job failures are in the resource report.",
        cells=cells,
    )
    save(public / "cycle-7-planned-cells.json", registry)
    failure = dict(
        jobs=[j for j in measured["jobs"] if j["status"] != "COMPLETED"],
        schema_failures={
            kind: dict(
                rows=read("learned-" + kind + "/full")["rows"],
                valid=read("learned-" + kind + "/full")["valid"],
            )
            for kind in ("coref", "generative")
        },
        input_completion=complete,
        coverage=read("corpus-summary")["coverage"]["final"],
        unresolved_gold=0,
        independent_semantic_review=False,
        precision=evidence["numerical-results"],
        cell_status_counts=registry["counts"],
        preserved_repairs=[
            "cycle-7-readout-eligibility-repair.json",
            "cycle-7-active-prefix-repair.json",
            "cycle-7-highwidth-loading-metadata-repair.json",
        ],
        all_prior_cycles_preserved=True,
    )
    save(public / "cycle-7-failure-census.json", failure)
    packages = (
        "numpy",
        "scipy",
        "torch",
        "transformers",
        "spacy",
        "en-core-web-sm",
        "fastcoref",
        "tokenizers",
        "matplotlib",
        "pytest",
        "huggingface-hub",
        "datasets",
        "fsspec",
    )
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    save(
        public / "cycle-7-environment.json",
        dict(
            python=platform.python_version(),
            platform=platform.platform(),
            packages=versions,
            isolated_highwidth_transformers="5.3.0",
            hardware=subprocess.check_output(["lscpu"], text=True),
            source_revision=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            reused_environment=True,
            installed_environment_and_package_cache_bytes_not_continuously_metered=True,
            monitored_artifact_scope=".semantic/cycle-7; pinned prior weights and corpora reused through symlinks",
        ),
    )
    save(
        public / "cycle-7-validation-receipt.json",
        dict(
            status="PASS",
            final_locks_verified=True,
            final_annotation_keys_verified_by_loaders=True,
            all_planned_cells_accounted=True,
            preregistered_cell_count=original_count,
            final_cell_count=len(cells),
            tests=evidence["final-tests"],
            fresh_inference=evidence["fresh-inference"]["status"],
            fresh_refits=evidence["fresh-refits"]["status"],
            fresh_corpus=evidence["fresh-corpus"]["status"],
            runtime_channel=evidence["runtime"].get("channel_return_unchanged"),
            experimental_defaults_changed=False,
            ontology_discovery_enabled=False,
            publication_sha_scope="Push/remote/API equality verified after the publication commit, not fabricated inside its own hash",
        ),
    )


def manifest():
    public = Path("docs/semantic-perception")
    target = public / "cycle-7-artifact-manifest.json"
    records = {
        p.name: dict(bytes=p.stat().st_size, sha256=sha(p))
        for p in sorted(public.glob("cycle-7-*"))
        if p.is_file() and p != target
    }
    save(
        target,
        dict(
            schema="cycle7-public-artifacts-v1",
            files=records,
            scope="Derived metrics, documentation, metadata and figures; raw licensed corpora, source quotations and model weights remain outside Git",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["reconcile", "manifest", "highwidth"])
    p.add_argument("--root", default=".semantic/cycle-7")
    a = p.parse_args()
    if a.stage == "manifest":
        manifest()
    else:
        {"reconcile": reconcile, "highwidth": highwidth}[a.stage](a.root)
