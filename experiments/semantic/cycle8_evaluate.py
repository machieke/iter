"""Fresh Cycle 8 scoring and development-only selection across fixed families."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from perception.representations import unit

from .cycle4_corpus import save
from .cycle6_corpus import sha
from .cycle7_evaluate import score
from .cycle7_metrics import paired, ratio_interval
from .cycle8_data import Evaluation, gate, read
from .cycle8_student import fuse, lease

BASIS_NAMES = {"orthogonal": "adawidth-adaptation", "mrl": "native-mrl"}


def registry(root):
    root = Path(root)
    from .cycle6_extract import Data as TrainingData

    training = TrainingData(".semantic/cycle-6")
    training_rows = [r for r in training.rows if r["split"] == "train"]
    exposure = dict(
        supervised_query_concepts=sorted(
            {s for r in training_rows for s in r["senses"]}
        ),
        supervised_query_expressions=sorted({r["expression"] for r in training_rows}),
        inventory_concepts=sorted(p["id"] for p in training.inventory),
        scope="Query-label exposure distinct from offline prototype/negative exposure; final labels never read",
    )
    save(root / "training-exposure.json", exposure)
    prior = read("alignment-selection", ".semantic/cycle-7")
    development = read("map-development-metrics", ".semantic/cycle-7")
    maps = read("map-registry", ".semantic/cycle-7")
    maps.update(read("learned-map-registry", ".semantic/cycle-7"))
    maps.update(read("control-map-registry", ".semantic/cycle-7"))
    readouts = read("readout-registry", ".semantic/cycle-7")
    metrics = read("metric-registry", root)
    students = read("student-registry", root)
    result = {}
    for cell in read("plan", root)["cells"]:
        name, package = cell["id"], cell["package"]
        entry = None
        if package == "WP02" and name.startswith("frozen-"):
            a, b, seed, kind = (cell[k] for k in ("source", "target", "seed", "kind"))
            direction = prior["directions"][f"{a}-{b}"]
            if kind in {"selected", "baseline", "baseline-conditioned"}:
                chosen = "baseline" if kind == "baseline-conditioned" else kind
                old = development[direction[chosen]["cells"][seed]]
                entry = maps[old["map"]]
                view = "conditioned" if kind == "baseline-conditioned" else old["view"]
            else:
                n = direction["baseline"]["group"][2]
                entry = maps.get(f"{a}-{b}-{n}-{seed}-{kind}")
                view = "conditioned" if kind.startswith("selected-") else "native"
            if entry is not None:
                result[name] = dict(
                    category="frozen",
                    identity=cell,
                    entry=entry,
                    view=view,
                    status=entry.get("status", "COMPLETED"),
                )
        elif package == "WP03":
            entry = metrics.get(name)
            if entry is not None:
                result[name] = dict(
                    category="metric",
                    identity=cell,
                    entry=entry,
                    status=entry["status"],
                )
        elif package == "WP04" and name.startswith("student-"):
            entry = students.get(name)
            if entry is not None:
                result[name] = dict(
                    category="student",
                    identity=cell,
                    entry=entry,
                    status=entry["status"],
                )
        elif package == "WP06" and name.startswith("width-"):
            model, seed, basis = (cell[k] for k in ("model", "seed", "basis"))
            entry = readouts[f"{model}-{seed}-{BASIS_NAMES.get(basis,basis)}"]
            result[name] = dict(
                category="width", identity=cell, entry=entry, status=entry["status"]
            )
    expected = sum(
        c["package"] in {"WP02", "WP03", "WP04", "WP06"}
        and c["id"].startswith(
            ("frozen-", "metric-", "native-metric-", "student-", "width-")
        )
        for c in read("plan", root)["cells"]
    )
    if len(result) != expected:
        raise ValueError(
            "Missing completed or explicitly unavailable method registry entries"
        )
    for m in range(3):
        result[f"native-{m}"] = dict(
            category="native", identity=dict(model=m), status="COMPLETED"
        )
    for models in ((0, 1), (0, 2), (1, 2), (0, 1, 2)):
        name = "fusion-" + "-".join(map(str, models))
        result[name] = dict(
            category="fusion", identity=dict(models=list(models)), status="COMPLETED"
        )
    save(root / "method-registry.json", result)
    save(
        "docs/semantic-perception/cycle-8-model-map-readout-student-registry.json",
        result,
    )
    return result


def vectors(e, case, split):
    ids = np.array([i for i, r in enumerate(e.rows) if r["split"] == split], int)
    identity, category = case["identity"], case["category"]
    if category == "frozen":
        q, p, ids = e.mapping_vectors(case["entry"], split, case["view"])
        a, b = (case["entry"]["identity"][k] for k in ("source", "target"))
        return q, p, np.array(ids), e.complete[a][ids], e.complete[b][e.n :]
    if category == "metric":
        a, b = (identity[k] for k in ("source", "target"))
        arrays = np.load(case["entry"]["path"])
        q = (e.vectors[a][ids] @ arrays["linear"] + arrays["offset"]) @ arrays["factor"]
        p = e.vectors[b][e.n :] @ arrays["factor"]
        return q, p, ids, e.complete[a][ids], e.complete[b][e.n :]
    if category == "fusion":
        models = identity["models"]
        scales = read("teacher-training", e.root)["scales"]
        q = fuse([e.vectors[m][ids] for m in models], [scales[m] for m in models])
        p = fuse([e.vectors[m][e.n :] for m in models], [scales[m] for m in models])
        return (
            q,
            p,
            ids,
            np.all([e.complete[m][ids] for m in models], axis=0),
            np.all([e.complete[m][e.n :] for m in models], axis=0),
        )
    model = identity["model"]
    q, p = e.vectors[model][ids], e.vectors[model][e.n :]
    qvalid, pvalid = e.complete[model][ids], e.complete[model][e.n :]
    if category == "width":
        width = identity["width"]
        basis = np.load(case["entry"]["path"])["linear"][:, :width]
        q, p = q @ basis, p @ basis
    elif category == "student":
        arrays = np.load(case["entry"]["path"])
        q = unit(q) @ arrays["linear"] + arrays["offset"]
        if identity["kind"] != "native-supervised":
            p = fuse(
                [e.vectors[m][e.n :] for m in range(3)],
                read("teacher-training", e.root)["scales"],
            )
            pvalid = np.all([e.complete[m][e.n :] for m in range(3)], axis=0)
        if arrays["prototype_projection"].size:
            p = p @ arrays["prototype_projection"]
    return q, p, ids, qvalid, pvalid


def evaluate(e, case, split):
    started = time.perf_counter()
    if "entry" in case and sha(case["entry"]["path"]) != case["entry"]["sha256"]:
        raise ValueError("Frozen fitted artifact changed")
    q, p, ids, qvalid, pvalid = vectors(e, case, split)
    rows = [e.rows[i] for i in ids]
    value = score(q, p, rows, e.data.inventory, qvalid, pvalid)
    uq, up = unit(q), unit(p)
    dispersion = []
    gold_probability = []
    probability_squares = []
    columns = max(1, max(len(r["candidates"]) for r in rows))
    candidate_scores = np.full((len(rows), columns), -np.inf)
    candidate_gold = np.zeros((len(rows), columns), bool)
    for i, r in enumerate(rows):
        candidates = [
            e.data.lookup[c]
            for c in r["candidates"]
            if c in e.data.lookup and pvalid[e.data.lookup[c]]
        ]
        if not candidates or not qvalid[i]:
            dispersion.append(0.0)
            gold_probability.append(0.0)
            probability_squares.append(1.0)
            continue
        cosines = up[candidates] @ uq[i]
        candidate_scores[i, : len(candidates)] = cosines
        candidate_gold[i, : len(candidates)] = [
            e.data.inventory[c]["id"] in r["targets"] for c in candidates
        ]
        dispersion.append(float(np.var(cosines)))
        logits = (cosines - cosines.max()) / 0.1
        probability = np.exp(logits)
        probability /= probability.sum()
        gold_probability.append(
            float(
                sum(
                    v
                    for c, v in zip(candidates, probability)
                    if e.data.inventory[c]["id"] in r["targets"]
                )
            )
        )
        probability_squares.append(float(np.sum(probability**2)))
    value.update(
        query_valid=qvalid,
        dispersion=np.array(dispersion),
        gold_probability=np.array(gold_probability),
        probability_squares=np.array(probability_squares),
        candidate_scores=candidate_scores,
        candidate_gold=candidate_gold,
    )
    if case["category"] in {"native", "fusion", "student"}:
        top = np.full((len(ids), 20), -1, int)
        for start in range(0, len(ids), 64):
            scores = uq[start : start + 64] @ up.T
            scores[:, ~pvalid] = -np.inf
            order = np.argsort(-scores, axis=1, kind="stable")[:, :20]
            top[start : start + len(order)] = np.where(
                qvalid[start : start + len(order), None], order, -1
            )
        value["top20"] = top
    value["summary"].update(
        query_encoder_views_used=(
            case["identity"]["models"]
            if case["category"] == "fusion"
            else [case["identity"].get("model", case["identity"].get("source"))]
        ),
        required_query_encoder_passes=(
            len(case["identity"]["models"]) if case["category"] == "fusion" else 1
        ),
        scoring_scope="This scoring pass uses cached vectors; required query encoder counts are charged separately in direct latency, never inferred as free from cached scoring time",
        total_scoring_transform_seconds=time.perf_counter() - started,
        query_norm_quantiles=np.quantile(
            np.linalg.norm(q, axis=1), [0, 0.01, 0.5, 0.99, 1]
        ).tolist(),
        prototype_norm_quantiles=np.quantile(
            np.linalg.norm(p, axis=1), [0, 0.01, 0.5, 0.99, 1]
        ).tolist(),
        maximum_score_quantiles=np.quantile(
            value["maximum_score"], [0, 0.01, 0.5, 0.99, 1]
        ).tolist(),
    )
    return value


def load_result(root, split, name):
    with np.load(Path(root) / "scores" / split / (name + ".npz")) as a:
        return {k: a[k] for k in a.files}


def score_cases(root, split, names=None):
    e = Evaluation(root, split == "final")
    cases = read("method-registry", root)
    directory = e.root / "scores" / split
    directory.mkdir(parents=True, exist_ok=True)
    path = e.root / (split + "-metrics.json")
    metrics = json.loads(path.read_text()) if path.exists() else {}
    for name, case in cases.items():
        if names is not None and name not in names:
            continue
        if case["status"] != "COMPLETED":
            metrics[name] = dict(
                status=case["status"],
                reason=case["entry"].get(
                    "reason", "Representation contract unavailable"
                ),
            )
            continue
        if name in metrics:
            assert sha(directory / (name + ".npz")) == metrics[name]["score_hash"]
            continue
        lease()
        result = evaluate(e, case, split)
        summary = result.pop("summary")
        output = directory / (name + ".npz")
        np.savez(output, **result)
        metrics[name] = dict(status="COMPLETED", **summary, score_hash=sha(output))
        save(path, metrics)
        if len(metrics) % 20 == 0:
            print(
                json.dumps(dict(split=split, completed=len(metrics), latest=name)),
                flush=True,
            )
    save(path, metrics)
    return metrics


def select(root):
    root = Path(root)
    registry(root)
    metrics = score_cases(root, "development")
    lock = dict(
        directions={},
        students={},
        native_metrics={},
        seed_policy="Mean all three fixed seeds; chosen seed 0 for live cost timing, no best-seed search",
        input_hash=Evaluation(root).data.input_hash,
        fresh_development_only=True,
        prior_final_labels_used=False,
    )

    def pick(groups, metric="global_mrr"):
        scores = {
            kind: float(np.mean([metrics[n][metric] for n in names]))
            for kind, names in groups.items()
            if all(metrics.get(n, {}).get(metric) is not None for n in names)
        }
        if not scores:
            raise ValueError("No complete development selection family")
        selected = min(scores, key=lambda k: (-scores[k], k))
        return dict(kind=selected, cells=groups[selected], development=scores)

    for a in range(3):
        lock["students"][str(a)] = pick(
            {
                kind: [f"student-{a}-{s}-{kind}" for s in range(3)]
                for kind in (
                    "orthogonal",
                    "ridge",
                    "residual-fullkl",
                    "linear-fullkl",
                    "shared-fullkl",
                    "residual-sampled",
                    "residual-pairwise",
                    "residual-supervised",
                )
            }
        )
        lock["native_metrics"][str(a)] = pick(
            {
                kind: [f"native-metric-{a}-{s}-{kind}" for s in range(3)]
                for kind in ("diagonal", "lowrank", "full", "map")
            },
            "lexical_macro",
        )
        for b in range(3):
            if a == b:
                continue
            lock["directions"][f"{a}-{b}"] = pick(
                {
                    kind: [f"metric-{a}-{b}-{s}-{kind}" for s in range(3)]
                    for kind in (
                        "diagonal",
                        "lowrank",
                        "full",
                        "map",
                        "joint",
                        "householder",
                    )
                }
            )
    selected = [f"native-{m}" for m in range(3)] + ["fusion-0-1-2"]
    selected += [
        v["cells"][0]
        for group in (lock["students"], lock["native_metrics"], lock["directions"])
        for v in group.values()
    ]
    selected += [
        f"frozen-{a}-{b}-0-selected" for a in range(3) for b in range(3) if a != b
    ]
    selected += [f"student-{m}-0-native-supervised" for m in range(3)]
    lock["calibration_methods"] = sorted(set(selected))
    lock["grounding_family"] = len(lock["calibration_methods"]) * 4
    save(root / "retrieval-selection.json", lock)
    save("docs/semantic-perception/cycle-8-retrieval-selection.json", lock)
    score_cases(root, "calibration", lock["calibration_methods"])


def final(root):
    root = Path(root)
    metrics = score_cases(root, "final")
    e = Evaluation(root, True)
    rows = [r for r in e.rows if r["split"] == "final"]
    lock = read("retrieval-selection", root)
    live_cost = read("student-live-cost", root)

    def average(names, key):
        values = np.array([load_result(root, "final", n)[key] for n in names])
        return np.nanmean(values, axis=0)

    report = dict(
        directions={},
        students={},
        natives={m: metrics[f"native-{m}"] for m in range(3)},
        teacher=metrics["fusion-0-1-2"],
        family=dict(frozen=6, metric=6, student=3),
        scope="Fresh FEWS population; no longitudinal comparison to exposed prior finals",
        retrieval_recall_gates={},
    )
    for name in lock["calibration_methods"]:
        value = load_result(root, "final", name)
        known = value["known"]
        global_recall = ratio_interval(
            (value["rank"] <= 20) & known,
            known,
            rows,
            family=len(lock["calibration_methods"]),
        )
        lexical_recall = ratio_interval(
            (value["lexical_rr"] >= 0.1) & known,
            known,
            rows,
            family=len(lock["calibration_methods"]),
        )
        report["retrieval_recall_gates"][name] = dict(
            global_recall20=global_recall,
            lexical_recall10=lexical_recall,
            global_gate=(
                "PASS"
                if global_recall["conservative_envelope"]
                and global_recall["conservative_envelope"][0] >= 0.95
                else "FAIL"
            ),
            lexical_gate=(
                "PASS"
                if lexical_recall["conservative_envelope"]
                and lexical_recall["conservative_envelope"][0] >= 0.95
                else "FAIL"
            ),
        )
    for direction, selection in lock["directions"].items():
        a, b = map(int, direction.split("-"))
        baseline = average([f"frozen-{a}-{b}-{s}-baseline" for s in range(3)], "rr")
        native = load_result(root, "final", f"native-{b}")
        strongest = average(lock["native_metrics"][str(b)]["cells"], "correct")
        treatments = {}
        for kind, names in (
            ("frozen", [f"frozen-{a}-{b}-{s}-selected" for s in range(3)]),
            ("metric", selection["cells"]),
        ):
            rr, correct = average(names, "rr"), average(names, "correct")
            gain = paired(rr, baseline, rows, family=6)
            ni = paired(rr, native["rr"], rows, family=6)
            sense = paired(correct, strongest, rows, metric="macro", family=6)
            treatments[kind] = dict(
                cells=names,
                metrics=[metrics[n] for n in names],
                gain=gain,
                native_noninferiority=ni,
                sense_gain=sense,
                gain_gate="PASS" if gain["estimate"] >= 0.03 and gate(gain) else "FAIL",
                native_gate="PASS" if gate(ni, -0.05, False) else "FAIL",
                sense_gate=(
                    "PASS"
                    if sense["estimate"] is not None
                    and sense["estimate"] >= 0.05
                    and gate(sense)
                    else "FAIL"
                ),
            )
        report["directions"][direction] = treatments
        interaction = (
            average([f"metric-{a}-{b}-{s}-joint" for s in range(3)], "rr")
            - average([f"metric-{a}-{b}-{s}-map" for s in range(3)], "rr")
            - average([f"metric-{a}-{b}-{s}-lowrank" for s in range(3)], "rr")
            + baseline
        )
        report["directions"][direction]["map_metric_interaction"] = paired(
            interaction, np.zeros(len(rows)), rows, family=6
        )
    teacher = load_result(root, "final", "fusion-0-1-2")
    training = set(read("teacher-training", root)["inventory_ids"])
    exposure = read("training-exposure", root)
    trained_concepts = set(exposure["supervised_query_concepts"])
    trained_expressions = set(exposure["supervised_query_expressions"])
    for model, selection in lock["students"].items():
        names = selection["cells"]
        rr = average(names, "rr")
        native = load_result(root, "final", "native-" + model)
        # Per-seed binary success must be averaged, not ranks.
        r20 = np.mean(
            [load_result(root, "final", n)["rank"] <= 20 for n in names], axis=0
        )
        known = teacher["known"]
        recall = ratio_interval(r20 * known, known, rows, family=3)
        ni = paired(rr, teacher["rr"], rows, family=3)
        native_gain = paired(rr, native["rr"], rows, family=3)
        matched_native = paired(
            rr,
            average([f"student-{model}-{s}-native-supervised" for s in range(3)], "rr"),
            rows,
            family=3,
        )
        strata = {}
        for label, mask in (
            (
                "unseen_supervised_query_concept",
                np.array(
                    [
                        bool(r["targets"]) and not set(r["targets"]) & trained_concepts
                        for r in rows
                    ]
                ),
            ),
            (
                "unseen_training_expression",
                np.array(
                    [
                        bool(r["targets"])
                        and r["expression"] not in trained_expressions
                        for r in rows
                    ]
                ),
            ),
        ):
            subset = [r for r, m in zip(rows, mask) if m]
            strata[label] = dict(
                rows=len(subset),
                mrr=float(np.mean(rr[mask])) if mask.any() else None,
                recall20=float(np.mean(r20[mask])) if mask.any() else None,
                teacher_comparison=paired(
                    rr[mask], teacher["rr"][mask], subset, family=6
                ),
                prototype_definition_exposure="Allowed offline inventory and teacher negatives may include these concepts; not unseen-definition generalization",
            )
        top = load_result(root, "final", names[0])["top20"]
        overlap = [len(set(a) & set(b)) / 20 for a, b in zip(top, teacher["top20"])]
        report["students"][model] = dict(
            selected=selection,
            metrics=[metrics[n] for n in names],
            teacher_noninferiority=ni,
            native_gain=native_gain,
            matched_supervised_native_comparison=matched_native,
            heldout_strata=strata,
            recall20=recall,
            teacher_top20_overlap_seed0=float(np.mean(overlap)),
            complementary_rescue=dict(
                teacher_rescues=int(
                    np.sum((teacher["rank"] <= 20) & (native["rank"] > 20) & known)
                ),
                student_recovers_any_seed=int(
                    np.sum(
                        (r20 > 0)
                        & (teacher["rank"] <= 20)
                        & (native["rank"] > 20)
                        & known
                    )
                ),
                student_recovers_mean_seed=float(
                    np.sum(
                        r20 * (teacher["rank"] <= 20) * (native["rank"] > 20) * known
                    )
                ),
            ),
            heldout_inventory_concepts=sum(
                bool(r["targets"]) and not set(r["targets"]) & training for r in rows
            ),
            recall_gate=(
                "PASS"
                if recall["conservative_envelope"]
                and recall["conservative_envelope"][0] >= 0.95
                else "FAIL"
            ),
            teacher_gate="PASS" if gate(ni, -0.05, False) else "FAIL",
            cost_gate=live_cost["methods"]["student-" + model]["cost_gate"],
            end_to_end_cost=live_cost["methods"]["student-" + model],
        )
        value = report["students"][model]
        value["h2_gate"] = (
            "PASS"
            if all(
                value[k] == "PASS" for k in ("recall_gate", "teacher_gate", "cost_gate")
            )
            else "FAIL"
        )
    save(root / "retrieval-results.json", report)
    save("docs/semantic-perception/cycle-8-metric-distillation-results.json", report)
    save("docs/semantic-perception/cycle-8-final-method-metrics.json", metrics)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["selection", "final"])
    p.add_argument("--root", default=".semantic/cycle-8")
    a = p.parse_args()
    {"selection": select, "final": final}[a.stage](a.root)
