"""Nested retrieval, grouped development routers, and measured file-backed costs."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from perception.active import fit_conditional_gain, predict_conditional_gain
from perception.contracts import digest
from perception.representations import unit

from .cycle4_corpus import save
from .cycle4_metrics import balanced_weights
from .cycle5_calibrate import predict
from .cycle6_corpus import sha
from .cycle7_evaluate import score
from .cycle7_metrics import paired, ratio_interval
from .cycle7_primary import fit_logistic
from .cycle8_data import Evaluation

WIDTHS = (64, 128, 256, 512, 1024)


def folds(rows):
    # Connected source/expression components keep BOTH grouping axes disjoint.
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, r in enumerate(rows):
        for key in (("source", r["document"]), ("expression", r["expression"])):
            if key in seen:
                parent[find(i)] = find(seen[key])
            seen[key] = i
    return np.array(
        [
            int(digest(["cycle8-router-fold", rows[find(i)]["id"]]), 16) % 5
            for i in range(len(rows))
        ]
    )


def features(result, rows, previous=None):
    return np.column_stack(
        [
            result["gap"],
            result["entropy"],
            np.log1p([len(r["candidates"]) for r in rows]),
            np.array([not r["candidates"] for r in rows], float),
            (
                np.ones(len(rows))
                if previous is None
                else (result["best"] == previous["best"]).astype(float)
            ),
            result["maximum_score"],
        ]
    )


def route(
    stage_features,
    models,
    threshold,
    policy="conditional",
    seed=0,
    probabilities=None,
    global_gain=None,
):
    n = len(stage_features[0])
    if policy == "global":
        # A feature-independent global allocation matches the development
        # width histogram in quantiles; random uses independent Bernoulli draws.
        survival = 1.0
        masses = []
        for probability in probabilities:
            masses.append(survival * (1 - probability))
            survival *= probability
        masses.append(survival)
        quantiles = (np.arange(n) + 0.5) / n
        np.random.default_rng(seed).shuffle(quantiles)
        return np.searchsorted(np.cumsum(masses), quantiles, side="right").clip(
            0, len(WIDTHS) - 1
        )
    chosen = np.full(n, len(WIDTHS) - 1, int)
    active = np.ones(n, bool)
    rng = np.random.default_rng(seed)
    for stage in range(len(WIDTHS) - 1):
        if policy == "conditional":
            gain = predict_conditional_gain(models[stage], stage_features[stage])
        elif policy == "global":
            gain = np.full(n, global_gain[stage])
        else:
            gain = np.where(rng.random(n) < probabilities[stage], 1e9, -1e9)
        keep = gain > threshold * (WIDTHS[stage + 1] - WIDTHS[stage]) / WIDTHS[-1]
        stopped = active & ~keep
        chosen[stopped] = stage
        active &= keep
    return chosen


def chosen_values(results, choices, key):
    return np.array([results[int(stage)][key][i] for i, stage in enumerate(choices)])


def prefix_results(evaluation, model, basis, split):
    ids = [i for i, r in enumerate(evaluation.rows) if r["split"] == split]
    rows = [evaluation.rows[i] for i in ids]
    q = evaluation.vectors[model][ids]
    p = evaluation.vectors[model][evaluation.n :]
    results = []
    for width in WIDTHS:
        results.append(
            score(
                q @ basis[:, :width],
                p @ basis[:, :width],
                rows,
                evaluation.data.inventory,
                evaluation.complete[model][ids],
                evaluation.complete[model][evaluation.n :],
            )
        )
    return (
        ids,
        rows,
        results,
        [
            features(r, rows, results[i - 1] if i else None)
            for i, r in enumerate(results)
        ],
    )


def selection(root):
    from .cycle8_data import read

    evaluation = Evaluation(root)
    root = evaluation.root
    registry = read("readout-registry", ".semantic/cycle-7")
    lock = dict(
        models={},
        input_hash=evaluation.data.input_hash,
        seed_policy="Frozen Cycle 7 PSD geometry, seeds 0/1/2; fixed seed 0 live router; fresh grouped development only",
        primary_model=1,
        router_folds="Five source/expression connected-component folds",
        cost_model="Logical bytes for policy training; measured file/resident costs reported separately",
    )
    for model in range(3):
        entry = registry[f"{model}-0-psd-adaptation"]
        assert sha(entry["path"]) == entry["sha256"]
        basis = np.load(entry["path"])["linear"]
        _, rows, results, inputs = prefix_results(
            evaluation, model, basis, "development"
        )
        _, cal_rows, cal_results, cal_inputs = prefix_results(
            evaluation, model, basis, "calibration"
        )
        allocation = folds(rows)
        models, calibrators, oof, gains = [], [], [], []
        for stage in range(len(WIDTHS)):
            calibrators.append(
                fit_logistic(
                    cal_inputs[stage],
                    np.nan_to_num(cal_results[stage]["correct"], nan=0.0),
                )
            )
            if stage == len(WIDTHS) - 1:
                continue
            gain = 0.5 * (
                np.nan_to_num(results[stage + 1]["rr"])
                - np.nan_to_num(results[stage]["rr"])
                + np.nan_to_num(results[stage + 1]["correct"])
                - np.nan_to_num(results[stage]["correct"])
            )
            predicted = np.zeros(len(rows))
            for fold in range(5):
                train = allocation != fold
                test = ~train
                if test.any() and train.any():
                    fit = fit_conditional_gain(inputs[stage][train], gain[train])
                    predicted[test] = predict_conditional_gain(fit, inputs[stage][test])
            models.append(fit_conditional_gain(inputs[stage], gain))
            oof.append(predicted)
            gains.append(float(gain.mean()))
        weights, groups = balanced_weights(rows, results[-1]["known"])
        full_mrr = float(np.nanmean(results[-1]["rr"]))
        full_macro = (
            float(np.nansum(results[-1]["correct"] * weights))
            if weights.any()
            else None
        )
        attempts = []
        for threshold in (0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1):
            chosen = np.full(len(rows), len(WIDTHS) - 1, int)
            active = np.ones(len(rows), bool)
            for stage, gain in enumerate(oof):
                keep = gain > threshold * (WIDTHS[stage + 1] - WIDTHS[stage]) / 1024
                chosen[active & ~keep] = stage
                active &= keep
            rr = chosen_values(results, chosen, "rr")
            correct = chosen_values(results, chosen, "correct")
            attempts.append(
                dict(
                    threshold=threshold,
                    mrr=float(np.nanmean(rr)),
                    macro=(
                        float(np.nansum(correct * weights)) if weights.any() else None
                    ),
                    mean_width=float(np.mean(np.array(WIDTHS)[chosen])),
                    choices=chosen.tolist(),
                )
            )
        eligible = [
            v
            for v in attempts
            if full_macro is not None
            and v["mrr"] >= full_mrr - 0.01
            and v["macro"] >= full_macro - 0.01
        ]
        best = (
            min(eligible, key=lambda v: (v["mean_width"], v["threshold"]))
            if eligible
            else None
        )
        chosen = (
            np.array(best["choices"]) if best else np.full(len(rows), len(WIDTHS) - 1)
        )
        probabilities = [
            float(np.mean(chosen[chosen >= i] > i)) if np.any(chosen >= i) else 0.0
            for i in range(len(WIDTHS) - 1)
        ]
        lock["models"][str(model)] = dict(
            readout=entry,
            selected_kind="psd-adaptation",
            models=models,
            calibrators=calibrators,
            threshold=best["threshold"] if best else None,
            random_escalation_probabilities=probabilities,
            global_gain=gains,
            development_attempts=[
                {k: v for k, v in a.items() if k != "choices"} for a in attempts
            ],
            development_fold_counts=np.bincount(allocation, minlength=5).tolist(),
            development_full=dict(mrr=full_mrr, macro=full_macro, macro_groups=groups),
            fallback_full=best is None,
            variation_readouts=[
                registry[f"{model}-{seed}-psd-adaptation"] for seed in (1, 2)
            ],
        )
    save(root / "width-selection.json", lock)
    save("docs/semantic-perception/cycle-8-width-selection.json", lock)
    # These are attributed measured batch costs, explicitly not live end-to-end latency.
    costs = {
        f"native-{m}": dict(
            seconds=sum(
                t["seconds"]
                for t in read(f"native-{m}-pilot", root)["timings"]
                if t["role"] == "query"
            )
            / 64
        )
        for m in range(3)
    }
    save(root / "width-encoder-costs.json", dict(estimates=costs))


def prepare_index(root, model, basis, prototypes):
    directory = Path(root) / "width-index" / str(model)
    directory.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    native = unit(prototypes)
    projected = native @ basis
    paths = []
    start = 0
    for width in WIDTHS:
        base = directory / str(width)
        items = {
            "prototype": np.ascontiguousarray(projected[:, start:width]),
            "basis": np.ascontiguousarray(basis[:, start:width]),
            "norm": np.sum(projected[:, :width] ** 2, axis=1),
        }
        for name, value in items.items():
            value.astype("float64").tofile(str(base) + "-" + name + ".bin")
        paths.append(str(base))
        start = width
    # Full common orthogonal rotation preserves cosine, so the strongest full
    # reference skips that unnecessary transform and reads native prototypes.
    native.astype("float64").tofile(directory / "full-prototype.bin")
    np.ascontiguousarray(projected[:, :256]).tofile(
        directory / "direct-256-prototype.bin"
    )
    np.ascontiguousarray(basis[:, :256]).tofile(directory / "direct-256-basis.bin")
    return paths, dict(
        index_build_seconds=time.perf_counter() - started,
        index_bytes=sum(p.stat().st_size for p in directory.glob("*.bin")),
        prototype_count=len(prototypes),
        full_reference="Unrotated native cosine; skips the unnecessary full-width common rotation",
    )


def benchmark(root, model, basis, evaluation, ids, rows, choices, policy, config):
    directory = Path(root) / "width-index" / str(model)
    count = len(evaluation.data.inventory)
    width = basis.shape[0]
    selected = sorted(
        range(len(rows)), key=lambda i: digest(["cycle8-cost", rows[i]["id"]])
    )[:128]
    times = []
    reference = []
    bytes_read = []
    reference_bytes = []
    errors = []
    live_agreement = []
    components = {method: [] for method in ("adaptive", "full")}
    lookup = {p["id"]: j for j, p in enumerate(evaluation.data.inventory)}
    for i in selected:
        # Alternate order to reduce deterministic warm-cache favoritism.
        order = ("adaptive", "full") if i % 2 else ("full", "adaptive")
        values = {}
        for method in order:
            started = time.perf_counter()
            read = 0
            io_seconds = 0.0
            transform_seconds = 0.0
            search_seconds = 0.0
            query = unit(evaluation.vectors[model][ids[i] : ids[i] + 1])[0]

            def read_array(path, shape):
                nonlocal read, io_seconds
                t = time.perf_counter()
                raw = Path(path).read_bytes()
                read += len(raw)
                io_seconds += time.perf_counter() - t
                return np.frombuffer(raw, dtype="float64").reshape(shape)

            if method == "full":
                proto = read_array(directory / "full-prototype.bin", (count, width))
                t = time.perf_counter()
                scores = proto @ query
                search_seconds += time.perf_counter() - t
            elif policy == "fixed-256":
                transform = read_array(directory / "direct-256-basis.bin", (width, 256))
                proto = read_array(directory / "direct-256-prototype.bin", (count, 256))
                norm = read_array(directory / "256-norm.bin", (count,))
                t = time.perf_counter()
                q = query @ transform
                transform_seconds += time.perf_counter() - t
                t = time.perf_counter()
                scores = (proto @ q) / (np.linalg.norm(q) * np.sqrt(norm))
                search_seconds += time.perf_counter() - t
            else:
                dots = np.zeros(count)
                qnorm = 0.0
                last = 0
                previous_best = None
                live_stage = len(WIDTHS) - 1
                for stage, end in enumerate(WIDTHS):
                    if policy != "conditional" and stage > choices[i]:
                        break
                    base = directory / str(end)
                    delta = end - last
                    transform = read_array(str(base) + "-basis.bin", (width, delta))
                    proto = read_array(str(base) + "-prototype.bin", (count, delta))
                    norm = read_array(str(base) + "-norm.bin", (count,))
                    t = time.perf_counter()
                    q = query @ transform
                    transform_seconds += time.perf_counter() - t
                    t = time.perf_counter()
                    dots += proto @ q
                    qnorm += q @ q
                    scores = dots / np.maximum(np.sqrt(qnorm * norm), 1e-300)
                    search_seconds += time.perf_counter() - t
                    last = end
                    if policy != "conditional":
                        continue
                    best = int(scores.argmax())
                    candidates = [lookup[c] for c in rows[i]["candidates"]]
                    if candidates:
                        local = np.sort(scores[candidates])[::-1]
                        gap = local[0] - local[1] if len(local) > 1 else 0.0
                        p = np.exp((local - local.max()) / 0.1)
                        p /= p.sum()
                        entropy = -float(np.sum(p * np.log(np.maximum(p, 1e-300))))
                    else:
                        gap = entropy = 0.0
                    state = [
                        [
                            gap,
                            entropy,
                            np.log1p(len(candidates)),
                            float(not candidates),
                            float(previous_best is None or previous_best == best),
                            float(scores[best]),
                        ]
                    ]
                    previous_best = best
                    if (
                        policy == "conditional"
                        and stage < len(WIDTHS) - 1
                        and config["threshold"] is not None
                    ):
                        gain = float(
                            predict_conditional_gain(config["models"][stage], state)[0]
                        )
                        if (
                            gain
                            <= config["threshold"] * (WIDTHS[stage + 1] - end) / 1024
                        ):
                            live_stage = stage
                            break
                if policy == "conditional":
                    live_agreement.append(live_stage == choices[i])
                # All concepts remain eligible; no irreversible early shortlist.
            t = time.perf_counter()
            np.argsort(-scores, kind="stable")[:20]
            search_seconds += time.perf_counter() - t
            values[method] = (time.perf_counter() - started, read, scores)
            components[method].append(
                dict(
                    io_seconds=io_seconds,
                    transform_seconds=transform_seconds,
                    search_seconds=search_seconds,
                )
            )
        times.append(values["adaptive"][0])
        reference.append(values["full"][0])
        bytes_read.append(values["adaptive"][1])
        reference_bytes.append(values["full"][1])
        if choices[i] == len(WIDTHS) - 1:
            errors.append(float(np.max(abs(values["adaptive"][2] - values["full"][2]))))
    if errors and max(errors) > 1e-10:
        raise ValueError("Full-width incremental scores differ from native reference")
    return dict(
        policy=policy,
        observations=len(selected),
        mean_seconds=float(np.mean(times)),
        full_mean_seconds=float(np.mean(reference)),
        saving=1 - float(np.mean(times) / np.mean(reference)),
        actual_read_bytes=int(sum(bytes_read)),
        full_actual_read_bytes=int(sum(reference_bytes)),
        bytes_scope="Counted bytes returned by file reads, may be served by OS page cache; not claimed physical DRAM or disk traffic",
        maximum_full_width_accumulation_error=max(errors, default=None),
        live_router_agreement=(
            float(np.mean(live_agreement)) if live_agreement else None
        ),
        component_mean_seconds={
            method: {
                k: float(np.mean([v[k] for v in entries]))
                for k in ("io_seconds", "transform_seconds", "search_seconds")
            }
            for method, entries in components.items()
        },
        seconds=times,
        full_seconds=reference,
        ids=[rows[i]["id"] for i in selected],
        rows=[rows[i] for i in selected],
    )


def final(root):
    from .cycle8_data import read
    from .cycle8_evaluate import load_result

    evaluation = Evaluation(root, True)
    root = evaluation.root
    lock = json.loads((root / "width-selection.json").read_text())
    encoder_costs = json.loads((root / "width-encoder-costs.json").read_text())[
        "estimates"
    ]
    report = dict(
        models={},
        secondary_prefixes={},
        scope="Fresh quality on all observations; measured retrieval/transform cost on 128 hash-selected queries per model/policy; full encoder cost separate",
        physical_memory_traffic_measured=False,
    )
    for model in range(3):
        config = lock["models"][str(model)]
        entry = config["readout"]
        if sha(entry["path"]) != entry["sha256"]:
            raise ValueError("Selected readout changed")
        basis = np.load(entry["path"])["linear"]
        ids, rows, results, inputs = prefix_results(evaluation, model, basis, "final")
        weights, groups = balanced_weights(rows, results[-1]["known"])
        choices = {"fixed-full": np.full(len(rows), len(WIDTHS) - 1, int)}
        for stage, width in enumerate(WIDTHS[:-1]):
            choices[f"fixed-{width}"] = np.full(len(rows), stage, int)
        for method in ("conditional", "global", "random"):
            choices[method] = (
                route(
                    inputs,
                    config["models"],
                    config["threshold"],
                    method,
                    7,
                    config["random_escalation_probabilities"],
                    config["global_gain"],
                )
                if config["threshold"] is not None
                else choices["fixed-full"].copy()
            )
        oracle = choices["fixed-full"].copy()
        for stage in reversed(range(len(WIDTHS) - 1)):
            okay = (
                np.nan_to_num(results[stage]["rr"])
                >= np.nan_to_num(results[-1]["rr"]) - 0.01
            ) & (
                np.nan_to_num(results[stage]["correct"])
                >= np.nan_to_num(results[-1]["correct"])
            )
            oracle[okay] = stage
        choices["oracle"] = oracle
        _, index = prepare_index(
            root, model, basis, evaluation.vectors[model][evaluation.n :]
        )
        methods = {}
        for method, chosen in choices.items():
            rr = chosen_values(results, chosen, "rr")
            correct = chosen_values(results, chosen, "correct")
            confidence = np.array(
                [
                    predict(config["calibrators"][int(stage)], [inputs[int(stage)][i]])[
                        0
                    ]
                    for i, stage in enumerate(chosen)
                ]
            )
            accepted = confidence >= 0.95
            error = ~np.nan_to_num(correct, nan=0.0).astype(bool)
            value = dict(
                global_mrr=float(np.nanmean(rr)),
                macro_accuracy=float(np.nansum(correct * weights)),
                macro_groups=groups,
                mean_width=float(np.mean(np.array(WIDTHS)[chosen])),
                width_counts={
                    str(w): int(np.sum(chosen == i)) for i, w in enumerate(WIDTHS)
                },
                risk=ratio_interval(error & accepted, accepted, rows, family=4),
                known_coverage=ratio_interval(
                    accepted & results[-1]["known"],
                    results[-1]["known"],
                    rows,
                    family=4,
                ),
                mrr_comparison=paired(rr, results[-1]["rr"], rows, family=4),
                macro_comparison=paired(
                    correct, results[-1]["correct"], rows, metric="macro", family=4
                ),
                encoder_calls_per_query=1,
                encoder_savings_claimed=False,
            )
            if method in {"conditional", "global", "random", "fixed-256"}:
                cost = benchmark(
                    root, model, basis, evaluation, ids, rows, chosen, method, config
                )
                cost_rows = cost.pop("rows")
                normalized_saving = 1 - np.asarray(cost["seconds"]) / np.asarray(
                    cost["full_seconds"]
                )
                cost["paired_saving_interval"] = paired(
                    normalized_saving,
                    np.zeros(len(normalized_saving)),
                    cost_rows,
                    family=4,
                )

                def lower(comparison, margin):
                    return bool(comparison.get("groups")) and all(
                        g["adequate"] and g["adjusted"] and g["adjusted"][0] >= margin
                        for g in comparison["groups"].values()
                    )

                value["cost"] = cost
                encoder_seconds = encoder_costs[f"native-{model}"]["seconds"]
                value["end_to_end"] = dict(
                    encoder_seconds=encoder_seconds,
                    retrieval_transform_seconds=cost["mean_seconds"],
                    estimated_total_seconds=encoder_seconds + cost["mean_seconds"],
                    estimated_full_seconds=encoder_seconds + cost["full_mean_seconds"],
                    estimated_total_saving=1
                    - (encoder_seconds + cost["mean_seconds"])
                    / (encoder_seconds + cost["full_mean_seconds"]),
                    scope="Sum of measured development-attributed batched encoder time and measured final retrieval/transform time; not direct isolated end-to-end single-request latency",
                )
                value["gate"] = (
                    "PASS"
                    if cost["saving"] >= 0.25
                    and lower(cost["paired_saving_interval"], 0.25)
                    and lower(value["mrr_comparison"], -0.01)
                    and lower(value["macro_comparison"], -0.01)
                    and (method != "conditional" or cost["live_router_agreement"] == 1)
                    else "FAIL"
                )
            if method == "oracle":
                value["scope"] = (
                    "Uses final labels only as an unattainable upper diagnostic, never executed policy"
                )
            methods[method] = value
        report["models"][str(model)] = dict(
            selected_kind=config["selected_kind"],
            index=index,
            methods=methods,
            prefixes={str(w): r["summary"] for w, r in zip(WIDTHS, results)},
            seed_variation={
                str(entry["identity"]["seed"]): {
                    str(w): r["summary"]
                    for w, r in zip(
                        WIDTHS,
                        prefix_results(
                            evaluation, model, np.load(entry["path"])["linear"], "final"
                        )[2],
                    )
                }
                for entry in config["variation_readouts"]
            },
            budget_comparison="Fixed widths provide a cost/quality curve; random matches development escalation rates in expectation, not exact final realized cost. Compare measured costs before claiming budget parity.",
            actual_cost_parity={
                method: dict(
                    ratio=methods[method]["cost"]["mean_seconds"]
                    / methods["conditional"]["cost"]["mean_seconds"],
                    within_one_percent=abs(
                        methods[method]["cost"]["mean_seconds"]
                        / methods["conditional"]["cost"]["mean_seconds"]
                        - 1
                    )
                    <= 0.01,
                )
                for method in ("global", "random", "fixed-256")
            },
        )
        save(root / "width-results.json", report)
    # All other frozen bases remain a declared secondary 65-comparison family.
    # Three seed outcomes are averaged without selecting a final best seed.
    metrics = read("final-metrics", root)
    all_rows = [r for r in evaluation.rows if r["split"] == "final"]
    for model in range(3):
        native = load_result(root, "final", f"native-{model}")
        for kind in ("psd-adaptation", "orthogonal", "pca", "random", "mrl"):
            if kind == "mrl" and model in (1, 2):
                continue
            for width in WIDTHS:
                names = [f"width-{model}-{seed}-{kind}-{width}" for seed in range(3)]
                values = [load_result(root, "final", name) for name in names]
                rr = np.nanmean([v["rr"] for v in values], axis=0)
                correct = np.nanmean([v["correct"] for v in values], axis=0)
                report["secondary_prefixes"][f"{model}/{kind}/{width}"] = dict(
                    seeds=[0, 1, 2],
                    metrics=[metrics[name] for name in names],
                    mrr=paired(rr, native["rr"], all_rows, family=65),
                    macro=paired(
                        correct, native["correct"], all_rows, metric="macro", family=65
                    ),
                    status="SECONDARY",
                    no_cost_gate_claimed=True,
                )
    save(root / "width-results.json", report)
    save("docs/semantic-perception/cycle-8-width-results.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["selection", "final"])
    p.add_argument("--root", default=".semantic/cycle-8")
    a = p.parse_args()
    dict(selection=selection, final=final)[a.stage](a.root)
