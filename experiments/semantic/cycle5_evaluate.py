"""Locked final evaluation; every score is tied to exact source-qualified inputs."""

import argparse
import hashlib
import json
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from perception.contracts import digest
from perception.representations import unit

from .cycle4_corpus import save
from .cycle5_calibrate import (
    correct_labels,
    evaluate_policy,
    features,
    policies,
    predict,
    proper,
)
from .cycle5_corpus import load
from .cycle5_extract import Cache, Data
from .cycle5_metrics import cosine, gate, labeled, paired, ranks, summarize
from .cycle5_prototypes import CONTROLS, EXPERIENCE, build, score


def lock(root):
    root = Path(root)
    selections = {}
    calibrations = {}
    prototypes = {}
    for model in range(3):
        selections[str(model)] = json.loads(
            (root / f"selection-{model}.json").read_text()
        )
        calibrations[str(model)] = json.loads(
            (root / f"calibration-{model}.json").read_text()
        )
        prototypes[str(model)] = json.loads(
            (root / f"prototype-lock-{model}.json").read_text()
        )
        if calibrations[str(model)]["selection_hash"] != digest(selections[str(model)]):
            raise ValueError("Calibration belongs to another selected view")
        if prototypes[str(model)]["selection_hash"] != digest(selections[str(model)]):
            raise ValueError("Prototypes belong to another selected view")
    summary = json.loads((root / "corpus-summary.json").read_text())
    inventory = json.loads((root / "inventory.json").read_text())
    with (root / "rows.jsonl").open("rb") as handle:
        rows_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    if (
        rows_hash != summary["rows_sha256"]
        or digest(inventory) != summary["inventory_hash"]
    ):
        raise ValueError("Frozen observation or inventory content changed")
    if (
        hashlib.sha256((root / "manifest.json.gz").read_bytes()).hexdigest()
        != summary["manifest_hash"]
    ):
        raise ValueError("Frozen source manifest changed")
    selection = dict(
        models=selections,
        prototype_locks=prototypes,
        corpus_manifest_hash=summary["manifest_hash"],
        final_labels_opened=False,
        primary_transfer=dict(
            n=50000,
            seed=0,
            all_other_sizes="Learning curves; missing 50k cells cannot pass the full-size gate",
        ),
        canonical_anchor=2,
        score_precision="float64",
        routing_enabled=False,
        prototype_training_size=5000,
        comparison_families=dict(native=3, transfer=6, experience=3, natural=3),
    )
    calibration = dict(
        models=calibrations,
        selection_lock_hash=digest(selection),
        final_labels_opened=False,
        threshold_source="Development only",
        fit_source="Calibration only",
    )
    for name, value in [
        ("selection-lock", selection),
        ("calibration-lock", calibration),
    ]:
        save(root / (name + ".json"), value)
        save(Path("docs/semantic-perception") / ("cycle-5-" + name + ".json"), value)
    print("Locks written; commit both before final scoring", flush=True)


def final_data(root):
    root = Path(root)
    for name in ("selection-lock", "calibration-lock"):
        relative = "docs/semantic-perception/cycle-5-" + name + ".json"
        committed = subprocess.check_output(["git", "show", "HEAD:" + relative])
        if committed != (root / (name + ".json")).read_bytes():
            raise ValueError("Final scoring requires committed exact locks")
    selection = json.loads((root / "selection-lock.json").read_text())
    calibration = json.loads((root / "calibration-lock.json").read_text())
    if calibration["selection_lock_hash"] != digest(selection):
        raise ValueError("Lock pair does not match")
    data = Data(root)
    rows, inventory = load(root, final=True)
    summary = json.loads((root / "corpus-summary.json").read_text())
    with (root / "rows.jsonl").open("rb") as handle:
        rows_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    if (
        rows_hash != summary["rows_sha256"]
        or digest(inventory) != summary["inventory_hash"]
    ):
        raise ValueError("Frozen observation or inventory content changed")
    if (
        hashlib.sha256((root / "manifest.json.gz").read_bytes()).hexdigest()
        != summary["manifest_hash"]
    ):
        raise ValueError("Frozen source manifest changed")
    if summary["manifest_hash"] != selection["corpus_manifest_hash"]:
        raise ValueError("Final corpus differs from locked manifest")
    if (
        digest(json.loads((root / "sealed-final-labels.json").read_text()))
        != summary["sealed_label_hash"]
    ):
        raise ValueError("Final label artifact changed")
    ids = data.split("evaluation")
    final = labeled([rows[i] for i in ids], inventory)
    if len(final) != 5000:
        raise ValueError("The preregistered complete 5k final population is required")
    return data, ids, final, selection, calibration


def inventory_audit(p, inventory):
    hashes = Counter(hashlib.sha256(np.asarray(v).tobytes()).hexdigest() for v in p)
    heads = defaultdict(list)
    for i, r in enumerate(inventory):
        heads[r["text"][r["start"] : r["end"]].casefold()].append(i)
    near = total = 0
    cosines = []
    for indices in heads.values():
        if len(indices) < 2:
            continue
        values = unit(np.asarray(p[indices], float))
        similarity = values @ values.T
        upper = similarity[np.triu_indices(len(indices), 1)]
        total += len(upper)
        near += int((upper >= 1 - 1e-6).sum())
        cosines.extend(upper.tolist())
    return dict(
        prototypes=len(p),
        dimension=p.shape[1],
        exact_duplicate_groups=sum(v > 1 for v in hashes.values()),
        exact_duplicate_members=sum(v for v in hashes.values() if v > 1),
        same_head_groups=sum(len(v) > 1 for v in heads.values()),
        same_head_pairs=total,
        near_identical_same_head_pairs=near,
        same_head_mean_cosine=float(np.mean(cosines)) if cosines else None,
        near_identical_threshold=1 - 1e-6,
    )


def native(root, model):
    data, ids, rows, selection, calibration = final_data(root)
    mode = selection["models"][str(model)]["selected"]
    cache = Cache(data, model, mode)
    old = cache if mode == "native" else Cache(data, model, "native")
    prototype_ids = range(len(data.rows), len(data.items))
    q = cache.get(ids)
    p = cache.get(prototype_ids)
    values = cosine(q, p)
    baseline = (
        values if mode == "native" else cosine(old.get(ids), old.get(prototype_ids))
    )
    new_r = ranks(values, rows, data.inventory, True)
    old_r = ranks(baseline, rows, data.inventory, True)
    comparison = paired(
        new_r["correct"], old_r["correct"], rows, metric="macro", family=3
    )
    report = dict(
        model=model,
        mode=mode,
        observations=len(rows),
        space_id=cache.identity["space_id"],
        selected=summarize(values, rows, data.inventory),
        old=summarize(baseline, rows, data.inventory),
        sense_comparison=comparison,
        sense_gate=gate(comparison),
        prototype_audits=dict(
            selected=inventory_audit(p, data.inventory),
            old=inventory_audit(old.get(prototype_ids), data.inventory),
        ),
        selected_equals_old=mode == "native",
    )
    cal = calibration["models"][str(model)]
    x, best, indices = features(values, rows, data.aliases)
    scores = policies(x, cal["unknown_fit"])
    confidence = predict(cal["correctness_fit"], x)
    correct = correct_labels(best, rows, data.inventory)
    report["calibration"] = {}
    for name, value in scores.items():
        report["calibration"][name] = evaluate_policy(
            value, confidence, correct, rows, x[:, 3] > 0, cal["policies"][name]
        )
    report["selected_unknown_policy"] = cal["selected_policy"]
    pu = scores[cal["selected_policy"]]
    report["probability_quality"] = proper(
        values, rows, data.inventory, indices, pu, cal["temperature"]
    )
    # Fixed 0.8 posterior threshold is an untuned descriptive comparator.
    report["fixed_point8"] = evaluate_policy(
        pu,
        confidence,
        correct,
        rows,
        x[:, 3] > 0,
        dict(unknown_threshold=0.8, known_threshold=0.8),
    )
    report["risk_coverage"] = [
        dict(
            threshold=float(t),
            accepted=int(((confidence >= t) & (x[:, 3] > 0)).sum()),
            error=float(1 - correct[(confidence >= t) & (x[:, 3] > 0)].mean())
            if ((confidence >= t) & (x[:, 3] > 0)).any()
            else None,
        )
        for t in np.linspace(0, 1, 21)
    ]
    report["equal_stratum_unknown_rate"] = float(
        np.mean(
            list(
                report["calibration"][cal["selected_policy"]][
                    "stratum_unknown_rates"
                ].values()
            )
        )
    )
    for name, s in [("selected", values), ("old", baseline)]:
        tied = np.isclose(s, s.max(1, keepdims=True), rtol=0, atol=1e-10)
        lookup = {p["id"]: i for i, p in enumerate(data.inventory)}
        credit = []
        for i, row in enumerate(rows):
            if row["targets"]:
                credit.append(
                    sum(tied[i, lookup[g]] for g in row["targets"]) / tied[i].sum()
                )
        report[name + "_tie_sensitivity"] = dict(
            top_tie_rate=float((tied.sum(1) > 1).mean()),
            fractional_top_tie_accuracy=float(np.mean(credit)),
        )
    out = data.root / "final-scores"
    out.mkdir(exist_ok=True)
    np.save(out / f"native-{model}.npy", values)
    np.savez(out / f"native-{model}-ranks.npz", **new_r)
    save(data.root / f"native-results-{model}.json", report)
    print(
        "NATIVE",
        model,
        report["sense_gate"],
        report["selected"]["alias_gated"],
        flush=True,
    )


def transfer(root):
    data, ids, rows, selection, _ = final_data(root)
    registry = json.loads((data.root / "fit-registry.json").read_text())
    report_path = data.root / "transfer-results.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    caches = {}
    native_rank = {}

    def cache(model, mode):
        key = (model, mode)
        if key not in caches:
            caches[key] = Cache(data, model, mode)
        return caches[key]

    for name, fit in registry.items():
        if name in report:
            if report[name]["fit_sha256"] != fit["sha256"]:
                raise ValueError("Scored map changed")
            continue
        identity = fit["identity"]
        source, target = identity["source"], identity["target"]
        sm, tm = identity["source_mode"], identity["target_mode"]
        a, b = cache(source, sm), cache(target, tm)
        if not a.completed.issuperset(ids) or not b.completed.issuperset(ids):
            continue
        if hashlib.sha256(Path(fit["path"]).read_bytes()).hexdigest() != fit["sha256"]:
            raise ValueError("Map checksum changed before scoring")
        params = np.load(fit["path"])
        q = a.get(ids).astype(float) @ params["linear"] + params["offset"]
        p = b.get(range(len(data.rows), len(data.items)))
        values = cosine(q, p)
        ranked = ranks(values, rows, data.inventory)
        key = (target, tm)
        if key not in native_rank:
            native_rank[key] = ranks(cosine(b.get(ids), p), rows, data.inventory)
        comparison = paired(
            ranked["mrr"],
            native_rank[key]["mrr"],
            rows,
            family=6 if name.startswith("primary") else 1,
        )
        gate_value = gate(comparison, -0.05)
        item = dict(
            fit_sha256=fit["sha256"],
            identity=identity,
            metrics=summarize(values, rows, data.inventory),
            target_native_mrr=float(np.nanmean(native_rank[key]["mrr"])),
            mrr_comparison=comparison,
            noninferiority=gate_value,
            primary_gate_cell=name.startswith("primary")
            and identity["n"] == 50000
            and identity["seed"] == 0,
            target_query_encodings_in_source_only_arm=0,
            target_query_encoders_in_oracle=1,
            query_rows=len(ids),
            geometry_rmse=float(np.sqrt(np.mean((q - b.get(ids)) ** 2))),
        )
        report[name] = item
        save(report_path, report)
        print(
            "TRANSFER",
            name,
            item["metrics"]["ungated"]["known_mrr"],
            gate_value,
            flush=True,
        )


def prototypes(root, model):
    data, ids, rows, selection, _ = final_data(root)
    chosen = selection["prototype_locks"][str(model)]
    mode = selection["models"][str(model)]["selected"]
    cache = Cache(data, model, mode)
    q = cache.get(ids)
    report = dict(
        model=model, selected=chosen["selected"], budgets={}, observations=len(ids)
    )
    chosen_scores = {}
    for budget in (1, 5, 10, 25):
        pack = build(data, cache, budget)
        if (
            pack["audit"]["training_hash"]
            != chosen["budgets"][str(budget)]["audit"]["training_hash"]
        ):
            raise ValueError("Prototype training changed")
        methods = {}
        for method in ("definition",) + EXPERIENCE + CONTROLS:
            started = time.perf_counter()
            values = score(method, q, pack)
            methods[method] = summarize(values, rows, data.inventory)
            counts = np.bincount(
                np.argmax(values, axis=1), minlength=len(data.inventory)
            )
            methods[method]["retrieval_seconds"] = time.perf_counter() - started
            methods[method]["ungated_hubness"] = dict(
                top1_share=float(counts.max() / len(rows)),
                distinct_retrieved_concepts=int((counts > 0).sum()),
                top10_share=float(np.sort(counts)[-10:].sum() / len(rows)),
            )
            if budget == chosen["selected"]["budget"] and method in {
                chosen["selected"]["method"],
                chosen["selected"]["matched_control"],
                "definition",
            }:
                chosen_scores[method] = ranks(values, rows, data.inventory, True)[
                    "correct"
                ]
        report["budgets"][str(budget)] = dict(audit=pack["audit"], methods=methods)
        save(data.root / f"prototype-results-{model}.json", report)
    exp = chosen_scores[chosen["selected"]["method"]]
    control = chosen_scores[chosen["selected"]["matched_control"]]
    report["matched_supervision_comparison"] = paired(
        exp, control, rows, metric="macro", family=3
    )
    report["definition_only_comparison"] = paired(
        exp, chosen_scores["definition"], rows, metric="macro", family=1
    )
    report["gate"] = gate(report["matched_supervision_comparison"])
    report["definition_comparison_uses_additional_labels"] = True
    save(data.root / f"prototype-results-{model}.json", report)
    print("EXPERIENCE", model, report["gate"], flush=True)


def factorial(root):
    data, ids, rows, _, _ = final_data(root)
    registry = json.loads((data.root / "fit-registry.json").read_text())
    cache = {}
    report = {}
    for source in range(3):
        for target in range(3):
            if source == target:
                continue
            values = {}
            for sv in ("old", "new"):
                for tv in ("old", "new"):
                    name = f"factorial-{source}-{target}-{sv}-{tv}-5000"
                    if name not in registry:
                        continue
                    fit = registry[name]
                    identity = fit["identity"]
                    keys = [
                        (source, identity["source_mode"]),
                        (target, identity["target_mode"]),
                    ]
                    for key in keys:
                        if key not in cache:
                            cache[key] = Cache(data, *key)
                    if (
                        hashlib.sha256(Path(fit["path"]).read_bytes()).hexdigest()
                        != fit["sha256"]
                    ):
                        raise ValueError("Factorial map checksum changed")
                    params = np.load(fit["path"])
                    q = (
                        cache[keys[0]].get(ids).astype(float) @ params["linear"]
                        + params["offset"]
                    )
                    p = cache[keys[1]].get(range(len(data.rows), len(data.items)))
                    scores = cosine(q, p)
                    values[sv, tv] = (
                        ranks(scores, rows, data.inventory),
                        ranks(scores, rows, data.inventory, True),
                    )
            result = dict(
                status="COMPLETED" if len(values) == 4 else "BLOCKED_RESOURCE",
                matched_training_pairs=5000,
                comparisons={},
                scope="Within-checkpoint source-view and target-definition-view effects with refitted maps; does not identify a unique cause of asymmetry",
            )
            for old, new, label in [
                (("old", "old"), ("new", "old"), "source_at_old_inventory"),
                (("old", "new"), ("new", "new"), "source_at_new_inventory"),
                (("old", "old"), ("old", "new"), "inventory_at_old_source"),
                (("new", "old"), ("new", "new"), "inventory_at_new_source"),
            ]:
                if old in values and new in values:
                    result["comparisons"][label] = dict(
                        mrr=paired(values[new][0]["mrr"], values[old][0]["mrr"], rows),
                        macro=paired(
                            values[new][1]["correct"],
                            values[old][1]["correct"],
                            rows,
                            metric="macro",
                        ),
                        exploratory=True,
                    )
            if len(values) == 4:
                result["mrr_interaction"] = paired(
                    values["new", "new"][0]["mrr"] - values["old", "new"][0]["mrr"],
                    values["new", "old"][0]["mrr"] - values["old", "old"][0]["mrr"],
                    rows,
                )
            report[f"{source}-{target}"] = result
            save(data.root / "factorial-results.json", report)


def experiential_transfer(root):
    """Fixed target-native experience; source query only, separate from same-instance matching."""
    data, ids, rows, selection, _ = final_data(root)
    registry = json.loads((data.root / "fit-registry.json").read_text())
    caches = {
        m: Cache(data, m, selection["models"][str(m)]["selected"]) for m in range(3)
    }
    report = {}
    for source in range(3):
        for target in range(3):
            if source == target:
                continue
            names = [f"primary-{source}-{target}-{n}-0" for n in (5000, 50000)]
            chosen = selection["prototype_locks"][str(target)]
            budget, method = chosen["selected"]["budget"], chosen["selected"]["method"]
            pack = build(data, caches[target], budget)
            if pack["audit"]["training_hash"] != chosen["selected_training_hash"]:
                raise ValueError("Transferred target experience changed")
            native = score(method, caches[target].get(ids), pack)
            native_rank = ranks(native, rows, data.inventory)
            for name in names:
                if name not in registry:
                    report[name] = dict(
                        status="BLOCKED_RESOURCE", reason="Exact paired fit unavailable"
                    )
                    continue
                fit = registry[name]
                if (
                    hashlib.sha256(Path(fit["path"]).read_bytes()).hexdigest()
                    != fit["sha256"]
                ):
                    raise ValueError("Experiential transfer map changed")
                params = np.load(fit["path"])
                q = (
                    caches[source].get(ids).astype(float) @ params["linear"]
                    + params["offset"]
                )
                experience = score(method, q, pack)
                definitions = score("definition", q, pack)
                control = score(chosen["selected"]["matched_control"], q, pack)
                report[name] = dict(
                    status="COMPLETED",
                    fit_sha256=fit["sha256"],
                    target_prototypes=chosen["selected"],
                    training_label_hash=pack["audit"]["training_hash"],
                    metrics=summarize(experience, rows, data.inventory),
                    same_instance_matching=False,
                    target_query_encodings_in_transfer_arm=0,
                    source_query_encoders=1,
                    prototype_space=caches[target].identity["space_id"],
                    supervision_matched=True,
                    native_comparison=paired(
                        ranks(experience, rows, data.inventory)["mrr"],
                        native_rank["mrr"],
                        rows,
                    ),
                    matched_control_comparison=paired(
                        ranks(experience, rows, data.inventory, True)["correct"],
                        ranks(control, rows, data.inventory, True)["correct"],
                        rows,
                        metric="macro",
                    ),
                    definition_comparison_additional_labels=paired(
                        ranks(experience, rows, data.inventory, True)["correct"],
                        ranks(definitions, rows, data.inventory, True)["correct"],
                        rows,
                        metric="macro",
                    ),
                    exploratory=True,
                )
                save(data.root / "experiential-transfer-results.json", report)
    save(data.root / "experiential-transfer-results.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-5")
    p.add_argument("--model", type=int)
    p.add_argument(
        "--phase",
        choices=[
            "lock",
            "native",
            "transfer",
            "prototypes",
            "experiential_transfer",
            "factorial",
        ],
        required=True,
    )
    a = p.parse_args()
    if a.phase in {"native", "prototypes"}:
        globals()[a.phase](a.root, a.model)
    else:
        globals()[a.phase](a.root)
