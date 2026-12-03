"""Resident/file exact-search measurements and preregistered precision simulation."""

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

from perception.contracts import digest
from perception.representations import unit

from .cycle4_corpus import save
from .cycle5_extract import Cache
from .cycle6_extract import Data as Data6
from .cycle7_extract import MODES
from .cycle7_extract import Data as Data7
from .cycle8_data import Evaluation, read
from .cycle8_student import lease


def power(root):
    root = Path(root)
    summary = read("corpus-summary", root)
    rows = [json.loads(line) for line in (root / "rows.jsonl").open()]
    available = sum(r["split"] == "final" for r in rows)
    rng = np.random.default_rng(7)
    reports = []
    # Analytical clustered SE with Monte Carlo replications of paired sample means.
    # This is design sensitivity, not an estimate of final effect or achieved power.
    for n in (available, 5000, 10000):
        for sd in (0.1, 0.25, 0.5):
            for cluster_size, icc in ((1, 0), (5, 0.1), (20, 0.3)):
                design = 1 + (cluster_size - 1) * icc
                se = sd * np.sqrt(design / n)
                for effect in (0, -0.005, -0.01, -0.02):
                    means = rng.normal(effect, se, size=20000)
                    lower = means - norm.ppf(1 - 0.025 / 4) * se
                    reports.append(
                        dict(
                            n=n,
                            paired_sd=sd,
                            cluster_size=cluster_size,
                            intraclass_correlation=icc,
                            effect=effect,
                            adjusted_half_width=float(norm.ppf(1 - 0.025 / 4) * se),
                            probability_noninferiority=float(np.mean(lower >= -0.01)),
                            replications=20000,
                            family=4,
                        )
                    )
    discordance = []
    for groups in (76, 200, 500):
        for rate in (0.02, 0.1, 0.3):
            se = np.sqrt(rate / groups)
            discordance.append(
                dict(
                    ambiguous_expression_groups=groups,
                    paired_discordance=rate,
                    adjusted_half_width=float(norm.ppf(1 - 0.025 / 4) * se),
                    normal_approximation=True,
                )
            )
    result = dict(
        seed=7,
        margin=0.01,
        available_final_mentions=available,
        corpus_hash=summary.get("rows_sha256"),
        simulations=reports,
        macro_group_sensitivity=discordance,
        final_labels_used=False,
        scope="Pre-final design sensitivity under declared variance, dependence and effect assumptions; no relaxed margins and no claim that simulated variance matches final data",
    )
    save(root / "power-plan.json", result)
    save("docs/semantic-perception/cycle-8-power-plan.json", result)


def exact_top(scores, k=20):
    output = []
    for values in scores:
        cutoff = np.partition(values, -k)[-k]
        above = np.flatnonzero(values > cutoff)
        tied = np.flatnonzero(values == cutoff)[: k - len(above)]
        candidates = np.concatenate([above, tied])
        order = np.lexsort((candidates, -values[candidates]))
        output.append(candidates[order])
    return np.asarray(output)


def distribution(values):
    a = np.asarray(values, float)
    return dict(
        count=len(a),
        mean=float(a.mean()),
        p50=float(np.quantile(a, 0.5)),
        p95=float(np.quantile(a, 0.95)),
        p99=float(np.quantile(a, 0.99)),
    )


def benchmark(root):
    root = Path(root)
    evaluation = Evaluation(root)
    # No final query or label is needed for performance-only population scaling.
    ids = sorted(
        (i for i, r in enumerate(evaluation.rows) if r["split"] != "final"),
        key=lambda i: digest(["cycle8-resident-query", evaluation.rows[i]["id"]]),
    )[:128]
    if len(ids) != 128:
        raise ValueError("Exact registered performance cohort unavailable")
    queries = unit(evaluation.vectors[1][ids])
    if not evaluation.complete[1][ids].all():
        raise ValueError("Incomplete benchmark inputs")
    basis = np.load(
        read("readout-registry", ".semantic/cycle-7")["1-0-psd-adaptation"]["path"]
    )["linear"]
    cases = [c for c in read("plan", root)["cells"] if c["package"] == "WP07"]
    output = root / "resident-index-results.json"
    report = (
        read("resident-index-results", root)
        if output.exists()
        else dict(
            cells={},
            indices={},
            query_ids=[evaluation.rows[i]["id"] for i in ids],
            query_hash=digest([evaluation.rows[i]["id"] for i in ids]),
            precision="float64",
            blas_threads=1,
            model=1,
            query_cohort_scope="128 hash-selected fresh nonfinal queries, identical across every inventory/seed/storage/width",
            physical_dram_bytes_measured=False,
            cold_definition="First search/read in this process for this cell; OS page cache is not evicted",
            host_contention="Other registered fits/inference and unrelated host workloads may overlap; randomized case order and three seeds retained",
        )
    )
    for name in ("fresh", "cycle7-13151", "cycle6-real"):
        lease()
        if name == "fresh":
            prototypes = np.asarray(evaluation.vectors[1][evaluation.n :], float)
        else:
            data = (
                Data7(".semantic/cycle-7")
                if name == "cycle7-13151"
                else Data6(".semantic/cycle-6")
            )
            cache = Cache(data, 1, MODES[1])
            prototypes = np.asarray(
                cache.get(range(len(data.rows), len(data.items))), float
            )
        directory = root / "resident-indices" / name
        directory.mkdir(parents=True, exist_ok=True)
        built = time.perf_counter()
        native = unit(prototypes)
        for width in (64, 128, 256, 512, 1024):
            path = directory / (str(width) + ".npy")
            # Optimized full reference avoids a cosine-invariant full rotation.
            values = native if width == 1024 else unit(prototypes @ basis[:, :width])
            if not path.exists():
                np.save(path, values)
        report["indices"][name] = dict(
            rows=len(prototypes),
            build_seconds=time.perf_counter() - built,
            bytes=sum(p.stat().st_size for p in directory.glob("*.npy")),
            full_reference="Unrotated native cosine",
            lower_width="Frozen BGE PSD nested basis; norms computed offline",
        )
        selected = [c for c in cases if c["inventory"] == name]
        for seed in range(3):
            ordered = [c for c in selected if c["seed"] == seed]
            np.random.default_rng(seed).shuffle(ordered)
            for cell in ordered:
                if cell["id"] in report["cells"]:
                    continue
                lease()
                width, batch, storage = (cell[k] for k in ("width", "batch", "storage"))
                path = directory / (str(width) + ".npy")
                resident = np.load(path) if storage == "resident" else None
                repeats = []
                for repetition in range(4):
                    latency, transform, search, reads = [], [], [], []
                    for start in range(0, len(ids), batch):
                        t0 = time.perf_counter()
                        q = queries[start : start + batch]
                        if width != 1024:
                            q = unit(q @ basis[:, :width])
                        t1 = time.perf_counter()
                        p = (
                            resident
                            if resident is not None
                            else np.load(path, mmap_mode="r")
                        )
                        # Explicit inventory blocks bound score working memory.
                        blocks = [q @ p[i : i + 4096].T for i in range(0, len(p), 4096)]
                        scores = np.concatenate(blocks, axis=1)
                        top = exact_top(scores)
                        t2 = time.perf_counter()
                        if repetition == 0 and start == 0:
                            reference = q @ np.asarray(p).T
                            if not np.array_equal(
                                top,
                                np.argsort(-reference, axis=1, kind="stable")[:, :20],
                            ):
                                raise ValueError(
                                    "Blocked exact search disagrees with FP64 stable reference"
                                )
                        latency.extend([(t2 - t0) / len(q)] * len(q))
                        transform.extend([(t1 - t0) / len(q)] * len(q))
                        search.extend([(t2 - t1) / len(q)] * len(q))
                        reads.append(int(p.nbytes))
                        if resident is None:
                            del p
                    repeats.append(
                        dict(
                            repetition=repetition,
                            latency_per_query=distribution(latency),
                            total_seconds=float(sum(latency)),
                            throughput_queries_per_second=len(ids) / sum(latency),
                            transform_seconds=float(sum(transform)),
                            search_and_read_seconds=float(sum(search)),
                            logical_index_bytes=int(sum(reads)),
                        )
                    )
                report["cells"][cell["id"]] = dict(
                    status="COMPLETED",
                    identity=cell,
                    index_rows=len(prototypes),
                    index_bytes=path.stat().st_size,
                    first_read=repeats[0],
                    warm=repeats[1:],
                    peak_process_rss_bytes=resource.getrusage(
                        resource.RUSAGE_SELF
                    ).ru_maxrss
                    * 1024,
                    exact_top20_verified=True,
                )
                save(output, report)
                print(
                    json.dumps(
                        dict(
                            cell=cell["id"],
                            mean_seconds=float(
                                np.mean(
                                    [
                                        r["latency_per_query"]["mean"]
                                        for r in repeats[1:]
                                    ]
                                )
                            ),
                        )
                    ),
                    flush=True,
                )
        del prototypes, native
    save("docs/semantic-perception/cycle-8-resident-index-benchmarks.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["power", "benchmark"])
    p.add_argument("--root", default=".semantic/cycle-8")
    a = p.parse_args()
    {"power": power, "benchmark": benchmark}[a.stage](a.root)
