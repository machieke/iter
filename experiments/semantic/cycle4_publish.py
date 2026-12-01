"""Publish text-free results and explicit planned-cell statuses; never raw corpora."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from perception.contracts import digest

from .cycle4 import PAIRS, SIZES
from .cycle4_corpus import save


def read(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


def compact(value):
    if isinstance(value, dict):
        return {
            key: (
                dict(
                    length=len(item),
                    sha256=hashlib.sha256(json.dumps(item).encode()).hexdigest(),
                    complete_values="cycle-4-fit-manifest.json.gz",
                )
                if key == "spectrum"
                else compact(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [compact(item) for item in value]
    return value


def run(root, output):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    result = read(root / "results.json")
    if not result or not (root / "gates.json").exists():
        raise ValueError("Complete scoring and gate evaluation before publication")
    calibration = read(root / "calibration-lock.json", {})
    scored_manifest = {
        name: entry["method"] for name, entry in result["methods"].items()
    }
    if result.get("calibration_lock_id") != calibration.get(
        "calibration_lock_id"
    ) or digest(scored_manifest) != calibration.get("method_manifest_hash"):
        raise ValueError(
            "Every locked primary method must finish scoring before publication"
        )
    fits = read(root / "fit-manifest.json", {})
    auxiliary = read(root / "auxiliary-lock.json", {})
    auxiliary_results = read(root / "auxiliary-results.json", {})
    if (
        not auxiliary
        or auxiliary_results.get("lock_id") != auxiliary.get("lock_id")
        or set(auxiliary_results.get("methods", {}))
        != set(auxiliary.get("methods", {}))
        or set(auxiliary_results.get("wic", {})) != set(auxiliary.get("wic", {}))
    ):
        raise ValueError(
            "Every locked auxiliary method must finish final scoring before publication"
        )
    legacy = read(root / "legacy-fit-manifest.json", {})
    expected_legacy = {f"native-{m}" for m in range(3)} | {
        f"transfer-{a}-{b}{suffix}" for a, b in PAIRS for suffix in ("", "-5000")
    }
    if (
        set(read(root / "legacy-results.json", {}).get("methods", {}))
        != expected_legacy
    ):
        raise ValueError("Complete the matched 768D control scoring before publication")
    cells = []

    def add(name, status, evidence, reason=None, **details):
        cells.append(
            dict(id=name, status=status, evidence=evidence, reason=reason, **details)
        )

    def fit_cell(name, group, **details):
        add(
            name,
            "COMPLETED" if name in fits else "BLOCKED_RESOURCE",
            "cycle-4-fit-manifest.json.gz"
            if name in fits
            else "cycle-4-resource-report.json",
            None
            if name in fits
            else "Exact planned cell did not complete in the declared resource tier",
            group=group,
            **details,
        )

    for seed in range(3):
        for n in SIZES:
            for a, b in PAIRS:
                fit_cell(
                    f"absolute-{a}-{b}-{n}-{seed}",
                    "primary",
                    n=n,
                    seed=seed,
                    source=a,
                    target=b,
                    width=1024,
                )
    for kind in (
        "uncentered",
        "proper",
        "scaled",
        "norm_scaled",
        "ridge",
        "identity",
        "random",
        "shuffled",
    ):
        for a, b in PAIRS:
            fit_cell(f"{kind}-{a}-{b}", "primary-control", n=50000, seed=0)
    for kind in ("pca", "random_projection"):
        for d in (16, 64, 128, 256, 512, 768, 1024):
            for seed in range(3):
                for a, b in ((0, 1), (1, 0)):
                    fit_cell(
                        f"{kind}-{a}-{b}-{d}-{seed}",
                        "dimension",
                        dimension=d,
                        seed=seed,
                        n=50000,
                    )
    for reference in ("centroid", "isolated", "neutral"):
        for normalization in ("none", "before-subtraction", "after-subtraction"):
            for a, b in PAIRS:
                name = f"residual-{reference}-{normalization}-{a}-{b}"
                fit_cell(name, "residual")
                for suffix in ("-absolute-map", "-hybrid"):
                    scored = name + suffix in result["methods"]
                    add(
                        name + suffix,
                        "COMPLETED" if scored else "BLOCKED_RESOURCE",
                        "cycle-4-results-complete.json.gz",
                        group="derived-residual-scoring",
                    )
    for kind in ("displacement", "shuffled_delta"):
        for a, b in PAIRS:
            fit_cell(f"{kind}-{a}-{b}", "displacement")
    for family in ("absolute", "residual"):
        for a, b in PAIRS:
            fit_cell(
                f"context-shuffled-{family}-{a}-{b}",
                "within-expression-context-control",
            )
    for a, b in PAIRS:
        name = f"residual-random-{a}-{b}"
        add(
            name,
            "COMPLETED" if name in result["methods"] else "BLOCKED_RESOURCE",
            "cycle-4-results-complete.json.gz",
            group="residual-random-control",
        )
    for family in ("absolute", "residual", "displacement"):
        for a, b in PAIRS:
            fit_cell(f"canonical-{family}-{a}-{b}", "canonical")
    for seed in range(3):
        for n in SIZES if seed == 0 else (50000,):
            for a, b in [(a, b) for m in range(3) for a, b in ((3, m), (m, 3))]:
                name = f"highwidth-{a}-{b}-{n}-{seed}"
                add(
                    name,
                    "COMPLETED"
                    if name in fits
                    else "BLOCKED_RESOURCE"
                    if seed == 0
                    else "DEFERRED_RESOURCE",
                    "cycle-4-fit-manifest.json.gz"
                    if name in fits
                    else "cycle-4-resource-report.json",
                    None
                    if name in fits
                    else "Native 2560D bounded sample does not contain this exact size/seed",
                    group="highwidth",
                    n=n,
                    seed=seed,
                    source=a,
                    target=b,
                )
    expected = {c["id"] for c in cells}
    for name, method in fits.items():
        if name not in expected:
            add(
                name,
                "COMPLETED",
                "cycle-4-fit-manifest.json.gz",
                group=method["kind"],
                n=method.get("n"),
            )
    for name in legacy:
        add(
            "legacy-" + name,
            "COMPLETED",
            "cycle-4-legacy-fit-manifest.json.gz",
            group="768-control",
            n=legacy[name]["n"],
        )
    for representation in ("intended-output", "marked-target"):
        for model in range(3):
            name = f"native-{representation}-{model}"
            add(
                name,
                "COMPLETED"
                if name in auxiliary.get("methods", {})
                else "BLOCKED_RESOURCE",
                "cycle-4-auxiliary-results.json",
                group="output-representation",
                true_late_chunking=False,
            )
        for a, b in PAIRS:
            name = f"transfer-{representation}-{a}-{b}"
            add(
                name,
                "COMPLETED"
                if name in auxiliary.get("methods", {})
                else "BLOCKED_RESOURCE",
                "cycle-4-auxiliary-results.json",
                group="output-transfer",
                n=5000,
            )
    mrl_cells = {
        **{f"native-MRL-0-{d}": d for d in (64, 128, 256, 512, 768)},
        "native-MRL-2-512": 512,
        **{
            f"transfer-MRL-{a}-{b}-{d}": d
            for a, b in ((0, 2), (2, 0))
            for d in (512, 1024)
        },
    }
    for name, dimension in mrl_cells.items():
        add(
            name,
            "COMPLETED" if name in auxiliary.get("methods", {}) else "BLOCKED_RESOURCE",
            "cycle-4-auxiliary-results.json",
            group="documented-MRL",
            dimension=dimension,
        )
    for name in [f"native-{m}" for m in range(3)] + [
        f"transfer-{a}-{b}" for a, b in PAIRS
    ]:
        add(
            "WiC-" + name,
            "COMPLETED" if name in auxiliary.get("wic", {}) else "BLOCKED_RESOURCE",
            "cycle-4-auxiliary-results.json",
            group="natural-word-in-context-pairs",
            controlled_minimal_pairs=False,
        )
    for name, method in result["methods"].items():
        if method["method"]["kind"] in {
            "path",
            "fusion",
            "native_residual",
            "reference",
        }:
            add(
                name,
                "COMPLETED",
                "cycle-4-results-complete.json.gz",
                group=method["method"]["kind"],
            )
    for dimension in (64, 128, 256, 512, 768, 1024, 1536, 2048, 2560):
        name = f"unprompted-final-MRL-3-{dimension}"
        completed = name in result["methods"]
        add(
            name,
            "COMPLETED" if completed else "BLOCKED_RESOURCE",
            "cycle-4-results-complete.json.gz",
            None
            if completed
            else "Bounded native-span extraction did not complete the optional final-output cache; native span truncation is not substituted for MRL",
            group="highwidth-final-output-MRL",
            dimension=dimension,
        )
    recorded = {cell["id"] for cell in cells}
    for name, method in result["methods"].items():
        if name not in recorded:
            add(
                name,
                "COMPLETED",
                "cycle-4-results-complete.json.gz",
                group=method["method"]["kind"],
            )
    for model in (4, 5, 6, 7):
        add(
            f"local-model-{model}",
            "DEFERRED_RESOURCE" if model in (4, 5) else "DEFERRED_IMPLEMENTATION",
            "cycle-4-model-inventory.md",
            "Tier spent on mandatory independent 1024D checkpoints and native 2560D attempt"
            if model in (4, 5)
            else "Custom model code/output projection not reviewed or executed",
            group="additional-model",
        )
    for dimension in (3072, 4096):
        add(
            f"local-dimension-{dimension}",
            "DEFERRED_RESOURCE",
            "cycle-4-resource-report.json",
            "No completed native checkpoint with this width; not replaced by a 768D or padded vector",
            group="dimension",
        )
    for provider in (
        "openai-small",
        "openai-large",
        "google",
        "cohere-pro",
        "cohere-fast",
        "voyage",
        "voyage-context",
        "jina",
    ):
        add(
            "live-api-" + provider,
            "NOT_RUN_AUTHORIZATION",
            "cycle-4-api-capabilities.json",
            "Offline transport tests only; no live authorization or API spend",
            group="API",
        )
    for name, reason in {
        "voyage-compatible-identity-control": "Requires authorized live API or reviewed local projected implementation",
        "neutral-matched-position-carrier": "Executed fixed neutral carrier does not match each original target position",
        "syntactic-head-pooling": "No syntactic-head annotation; mean/first/last pools are separate executed views",
        "controlled-minimal-edit-pairs": "Natural WiC pairs are executed separately and do not establish the requested controlled minimal-edit coverage",
        "isolated-target-length-intervention": "Multiword subgroups and token pooling are evaluated; no matched intervention isolates span length from lexical content",
        "natural-progressive-corrections": "Authored fixtures do not establish natural dialogue correction",
        "natural-source-reliability": "Metadata separation implemented; no naturally calibrated source-reliability dataset",
        "prototype-dispersion-open-set-feature": "Open-set classifier uses maximum, margin, neighborhood mean and candidate count; residual compatibility is a separate calibrated method, not a fitted prototype-covariance feature",
        "natural-negation-modality-scope": "Optional heuristic adapter and authored diagnostics; no calibrated natural scope inference",
        "100k-alignment-grid": "Optional tier deferred after mandatory 50k primary grid",
    }.items():
        add(name, "DEFERRED", "cycle-4-package-matrix.md", reason, group="declared-gap")
    save(
        output / "cycle-4-planned-cells.json",
        dict(
            status_meaning="COMPLETED means executed, not a passed research gate",
            cells=cells,
            counts=dict(Counter(c["status"] for c in cells)),
        ),
    )

    # Full numeric diagnostics are compressed separately; no raw vectors/text.
    archives = {
        "fit-manifest": fits,
        "legacy-fit-manifest": legacy,
        "results-complete": compact(result),
        "auxiliary-lock": auxiliary,
    }
    for name, value in archives.items():
        (output / f"cycle-4-{name}.json.gz").write_bytes(
            gzip.compress(json.dumps(value, allow_nan=False).encode(), mtime=0)
        )
    copies = {
        "calibration-lock": "calibration-lock",
        "primary-fit-audit": "primary-fit-audit",
        "highwidth-fit-audit": "highwidth-fit-audit",
        "highwidth-reproduction": "highwidth-reproduction",
        "evaluation-start": "evaluation-start",
        "leakage-audit": "leakage-audit",
        "gates": "gates",
        "failure-census": "failure-census",
        "geometry-results": "geometry",
        "projection-energy-results": "projection-energy",
        "lexical-probe-results": "lexical-probes",
        "auxiliary-results": "auxiliary-results",
        "legacy-results": "legacy-results",
        "worker-results": "worker-verification",
        "worker-before-hash-optimization": "worker-before-hash-optimization",
        "latency-results": "latency",
        "registry-results": "registry",
        "ledger-benchmark": "ledger-benchmark",
        "fresh-reproduction": "fresh-reproduction",
        "baseline-fit-reproduction": "baseline-fit-reproduction",
        "fresh-tests": "fresh-tests",
        "pln-results": "pln",
        "pln-initial-installed-runtime": "pln-initial-installed-runtime",
        "highwidth-forecast": "highwidth-forecast",
        "highwidth-bounded-forecast": "highwidth-bounded-forecast",
        "highwidth-resource-amendment": "highwidth-resource-amendment",
        "high-final-output-attempt": "high-final-output-attempt",
        "deadline-enforcement": "deadline-enforcement",
        "auxiliary-extraction-status": "auxiliary-extraction-status",
        "prototype-context-audit": "prototype-context-audit",
        "corpus-id-repair": "corpus-id-repair",
    }
    for source, destination in copies.items():
        if (root / (source + ".json")).exists():
            save(
                output / f"cycle-4-{destination}.json", read(root / (source + ".json"))
            )
    for model in range(3):
        save(
            output / f"cycle-4-incremental-{model}.json",
            read(root / f"incremental-{model}.json"),
        )
        path = root / "extras" / f"diagnostic-{model}.json"
        preserved = root / "encoding-control-results" / path.name
        if preserved.exists():
            path = preserved
        if path.exists():
            save(output / f"cycle-4-encoding-diagnostic-{model}.json", read(path))
    resources = read(root / "performance-results.json", {})
    samples = (
        [
            json.loads(line)
            for line in (root / "resource-samples.jsonl").read_text().splitlines()
        ]
        if (root / "resource-samples.jsonl").exists()
        else []
    )
    resources["observed_process_sampling"] = dict(
        samples=len(samples),
        start=samples[0]["utc"] if samples else None,
        end=samples[-1]["utc"] if samples else None,
        maximum_aggregate_rss_kib=max(
            (s["aggregate_rss_kib"] for s in samples), default=0
        ),
        continuous_peak_monitor=False,
        scope="Processes matching the experiment monitor's command filter; not complete process-descendant or cgroup accounting",
    )
    resources["tier_deadlines_utc"] = dict(
        primary="2026-12-01T18:16:15+00:00", highwidth="2026-12-01T18:41:58+00:00"
    )
    resources["api_spend_usd"] = 0
    resources["local_compute_billing_usd"] = None
    resources["local_compute_billing_note"] = (
        "Existing local CPU; no billing meter, dollar cost not inferred from runtime"
    )
    save(output / "cycle-4-resource-report.json", resources)
    headlines = {
        name: dict(method=compact(v["method"]), metrics=v["metrics"]["source_disjoint"])
        for name, v in result["methods"].items()
        if name
        in {
            "native-0",
            "native-1",
            "native-2",
            "native-3",
            "native-fusion",
            "lexical-prior",
        }
        or v["method"]["kind"] == "primary"
        and v["method"]["n"] == 50000
        and v["method"]["seed"] == 0
    }
    summary = dict(
        task_contract=result["task_contract"],
        coverage=result["coverage"],
        selection_id=result["selection_id"],
        calibration_lock_id=result["calibration_lock_id"],
        fit_count=len(fits),
        fit_kinds=dict(Counter(m["kind"] for m in fits.values())),
        legacy_fit_count=len(legacy),
        auxiliary_map_count=sum(
            "file" in m for m in auxiliary.get("methods", {}).values()
        ),
        scored_methods=len(result["methods"]),
        headlines=headlines,
        gates=read(root / "gates.json"),
        complete_results="cycle-4-results-complete.json.gz",
        all_cells="cycle-4-planned-cells.json",
    )
    save(output / "cycle-4-results.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-4")
    p.add_argument("--output", default="docs/semantic-perception")
    args = p.parse_args()
    run(args.root, args.output)
