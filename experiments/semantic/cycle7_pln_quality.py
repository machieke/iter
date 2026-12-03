"""Actual PLN quality on natural dialogue candidate bindings, with calibrated truth conversion."""

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from perception.contracts import digest

from .cycle4_corpus import save
from .cycle5_calibrate import predict
from .cycle5_pln import REVISION
from .cycle6_corpus import sha
from .cycle7_dialogue import Linker, grouped_interval, load, observations
from .cycle7_primary import fit_logistic, logits


def binding_targets(observation, candidates, state, vocabulary):
    """Knownness uses the full inventory, including bindings retrieval missed."""
    values = {observation["value"].casefold()}
    values.update(c["value"].casefold() for c in candidates)
    gold = {
        (slot, value.casefold())
        for slot, supported in state.items()
        for value in supported
        if value.casefold() in values and value.casefold() in vocabulary.get(slot, ())
    }
    targets = [
        j
        for j, c in enumerate(candidates)
        if (c["slot"], c["value"].casefold()) in gold
    ]
    return bool(gold), targets


def correct_binding(prediction, case):
    return prediction in case["targets"] if case["known"] else prediction == -1


def cases(root, dialogues, linker, arm):
    result = []
    for dialogue in sorted(dialogues, key=lambda d: digest(d["id"]))[:64]:
        observed = observations(
            root, dialogue, "conservative" if arm == "automatic" else "gold"
        )
        previous = {}
        for turn in dialogue["turns"]:
            if turn["speaker"] != "USER":
                continue
            label = dialogue["labels"][turn["id"]]
            for number, observation in enumerate(observed[turn["id"]]):
                candidates = observation.get(
                    "alternatives",
                    [
                        dict(
                            slot=observation["slot"],
                            value=observation["value"],
                            score=observation["score"],
                        )
                    ],
                )
                candidates = [
                    c
                    for c in candidates
                    if c["value"] in linker.vocabulary.get(c["slot"], ())
                ]
                support = []
                known, targets = binding_targets(
                    observation, candidates, label["state"], linker.vocabulary
                )
                for j, candidate in enumerate(candidates):
                    base = float(1 - np.exp(-max(candidate["score"], 0)))
                    if observation["negated"]:
                        base = 0.05
                    coherent = previous.get(candidate["slot"]) == candidate["value"]
                    relation = 0.95 if coherent else 1.0
                    support.append([max(0.001, base), relation])
                identifier = f"{arm}:{turn['id']}:{number}"
                result.append(
                    dict(
                        id=identifier,
                        dialogue=dialogue["id"],
                        candidates=candidates,
                        support=support,
                        targets=targets,
                        known=known,
                        retrieval_miss=known and not targets,
                        correction=observation["slot"] in label["corrections"],
                        explicit_negation=observation["negated"],
                        evidence_id=identifier,
                        absent_relation_is_neutral=True,
                        input_hash=digest([observation, support, candidates]),
                    )
                )
                if not observation["negated"]:
                    previous[observation["slot"]] = observation["value"]
    return result


def run_pln(root, petta, cases, name):
    root, petta = Path(root), Path(petta).resolve()
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=petta, text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=petta, text=True
    ).strip()
    if revision != REVISION or dirty:
        raise ValueError("Natural PLN quality requires the clean pinned PeTTa runtime")
    lib = petta / "lib/lib_pln"
    if any(c.isspace() or c in '()"' for c in str(lib)):
        raise ValueError("Unsafe library path")
    output = root / "pln-quality"
    output.mkdir(exist_ok=True)
    identity = digest([[c["id"], c["input_hash"]] for c in cases])
    cache = output / (name + ".json")
    if cache.exists():
        cached = json.loads(cache.read_text())
        if cached["input_hash"] != identity or cached["revision"] != revision:
            raise ValueError("Natural PLN cache identity changed")
        return cached
    lines = [
        f"!(import! &self {lib})",
        "(= (prune $beliefs $withdrawn) (collapse (let (Sentence $x $stamp) (superpose $beliefs) (if (StampDisjoint $stamp $withdrawn) (Sentence $x $stamp) (empty)))))",
        "!(bind! belief-state (new-state ()))",
    ]
    queries = []
    for case in cases:
        for candidate, (strength, relation) in enumerate(case["support"]):
            i = len(queries)
            stamp = 10 + i * 3
            rules = f"(Sentence ((Implication (Cue ref value) (Compatible ref value)) (stv {relation:.12g} 0.9)) ({stamp + 1})) (Sentence ((Implication (Compatible ref value) (Conclusion ref value)) (stv 0.9 0.9)) ({stamp + 2}))"
            fact = f"(Sentence ((Cue ref value) (stv {strength:.12g} 0.8)) ({stamp}))"
            if i:
                lines += [
                    f"!(change-state! belief-state (prune (get-state belief-state) ({stamp - 3} {stamp - 2} {stamp - 1})))",
                    f"!(println! (cycle7-withdraw {i} (PLN.Query () (get-state belief-state) (Conclusion ref value) 0 40 40)))",
                ]
            lines += [
                f"!(change-state! belief-state (TupleConcat (get-state belief-state) ({rules} {fact})))",
                f"!(let ($tasks $beliefs) (PLN.Derive ({fact}) (get-state belief-state) 12 40 40) (change-state! belief-state $beliefs))",
                f"!(println! (cycle7-quality retained-{i} (PLN.Query () (get-state belief-state) (Conclusion ref value) 0 40 40)))",
                f"!(println! (cycle7-quality rebuild-{i} (PLN.Query ({rules} {fact}) (Conclusion ref value) 12 40 40)))",
            ]
            queries.append([case["id"], candidate])
    code = "\n".join(lines) + "\n"
    path = output / (name + ".metta")
    path.write_text(code)
    started = time.perf_counter()
    completed = subprocess.run(
        ["bash", str(petta / "run.sh"), str(path.resolve())],
        cwd=petta,
        capture_output=True,
        text=True,
        timeout=600,
    )
    (output / (name + ".stdout.log")).write_text(completed.stdout)
    (output / (name + ".stderr.log")).write_text(completed.stderr)
    if completed.returncode:
        raise RuntimeError("Natural PLN execution failed; raw logs preserved")
    clean = re.sub(r"\x1b\[[0-9;]*m", "", completed.stdout)
    matches = {
        (kind, int(index)): (float(s), float(c))
        for kind, index, s, c in re.findall(
            r"\(cycle7-quality (retained|rebuild)-(\d+) \(\(stv ([\d.eE+-]+) ([\d.eE+-]+)\)",
            clean,
        )
    }
    expected = {
        (kind, i) for kind in ("retained", "rebuild") for i in range(len(queries))
    }
    if set(matches) != expected:
        raise ValueError("Natural PLN output coverage mismatch")
    withdrawals = {int(i) for i in re.findall(r"\(cycle7-withdraw (\d+) \(\)\)", clean)}
    if withdrawals != set(range(1, len(queries))):
        raise ValueError("Natural PLN retained support was not completely withdrawn")
    drift = max(
        (
            max(
                abs(a - b)
                for a, b in zip(matches["retained", i], matches["rebuild", i])
            )
            for i in range(len(queries))
        ),
        default=0.0,
    )
    if drift > 1e-10:
        raise ValueError("Natural retained/rebuild truth drift")
    result = dict(
        input_hash=identity,
        revision=revision,
        clean_runtime=True,
        queries=queries,
        truths=[matches["retained", i] for i in range(len(queries))],
        maximum_truth_drift=drift,
        withdrawals=len(withdrawals),
        seconds=time.perf_counter() - started,
        program_hash=digest(code),
        semantics="Derived compatibility support; calibrated separately, not world truth or a posterior",
        retained_scope="Replaces all context-specific premise/rule stamps between bindings; no persistent unrelated graph benefit claimed",
    )
    save(cache, result)
    return result


def features(cases, pln, method):
    truth = {tuple(key): value for key, value in zip(pln["queries"], pln["truths"])}
    result = []
    for case in cases:
        matrix = []
        for j, (base, relation) in enumerate(case["support"]):
            value = (
                [base]
                if method == "none"
                else (
                    [base * relation * 0.9]
                    if method == "relational"
                    else list(truth[case["id"], j])
                )
            )
            matrix.append(value)
        result.append(np.asarray(matrix).reshape(-1, 2 if method == "pln" else 1))
    return result


def fit_method(cases, matrices):
    x = np.concatenate(matrices)
    y = np.array(
        [
            j in case["targets"]
            for case, matrix in zip(cases, matrices)
            for j in range(len(matrix))
        ],
        float,
    )
    fits = []
    for l2 in (0.01, 0.1, 1.0):
        fit = fit_logistic(x, y, l2)
        p = predict(fit, x)
        loss = float(
            -(
                y * np.log(np.maximum(p, 1e-12))
                + (1 - y) * np.log(np.maximum(1 - p, 1e-12))
            ).mean()
        )
        fits.append((loss, l2, fit))
    loss, _, fit = min(fits, key=lambda x: x[:2])
    row_features = []
    for matrix in matrices:
        values = np.sort(logits(fit, matrix))[::-1] if len(matrix) else np.array([])
        row_features.append(
            [
                values[0] if len(values) else 0.0,
                values[0] - values[1] if len(values) > 1 else 0.0,
                np.log1p(len(values)),
            ]
        )
    unknown_fit = fit_logistic(row_features, [not c["known"] for c in cases], 1.0)
    return dict(
        candidate_fit=fit,
        unknown_fit=unknown_fit,
        calibration_nll=loss,
        calibration_candidates=len(y),
        calibration_cases=len(cases),
        fitted_unknown_prior=float(np.mean([not c["known"] for c in cases])),
        known_retrieval_misses=sum(c["retrieval_miss"] for c in cases),
    )


def predictions(cases, matrices, fit):
    predictions, unknown, confidence, nll = [], [], [], []
    for case, matrix in zip(cases, matrices):
        if not len(matrix):
            predictions.append(-1)
            unknown.append(1.0)
            confidence.append(1.0)
            nll.append(0.0 if not case["known"] else -np.log(1e-12))
            continue
        values = logits(fit["candidate_fit"], matrix)
        ordered = np.sort(values)[::-1]
        row = [
            [
                ordered[0],
                ordered[0] - ordered[1] if len(ordered) > 1 else 0.0,
                np.log1p(len(values)),
            ]
        ]
        u = float(predict(fit["unknown_fit"], row)[0])
        p = np.exp(values - values.max())
        p = p / p.sum() * (1 - u)
        p = np.append(p, u)
        winner = int(p.argmax())
        predictions.append(-1 if winner == len(matrix) else winner)
        unknown.append(u)
        confidence.append(float(p.max()))
        targets = case["targets"] if case["known"] else [len(matrix)]
        nll.append(-np.log(max(p[targets].sum(), 1e-12)))
    return np.array(predictions), np.array(unknown), np.array(confidence), np.array(nll)


def run(root, petta, stage):
    root = Path(root)
    corpus, schemas = load(root, stage == "final")
    linker = Linker(corpus, schemas)
    lock_path = root / "pln-quality-selection.json"
    lock = (
        json.loads(lock_path.read_text())
        if stage == "final"
        else dict(
            corpus_hash=sha(root / "sgd-corpus.json"),
            vocabulary_hash=linker.identity,
            arms={},
            natural_endpoint="Slot-value binding compatibility with current annotated dialogue state, not lexical WSD",
            unknown_definition="No binding for the observed/canonical value is supported by current state in the full frozen inventory; retrieval misses remain known errors. This is unsupported-binding rejection, not FEWS missing-sense detection.",
            label_contract="full-inventory-knownness-v2",
            automatic_inputs="Conservative text/public-schema/training-vocabulary observations; no gold service or relations",
            subset="First 64 dialogues per split sorted by SHA256 of source-prefixed ID",
            runtime_revision=REVISION,
        )
    )
    result = dict(arms={}, comparisons={}, scope=lock.get("natural_endpoint"))
    for arm in ("automatic", "gold"):
        population = cases(
            root, corpus["final" if stage == "final" else "calibration"], linker, arm
        )
        raw = run_pln(root, petta, population, stage + "-" + arm)
        outcomes = {}
        if stage == "selection":
            lock["arms"][arm] = {}
        result["arms"][arm] = dict(
            cases=len(population),
            dialogues=len({c["dialogue"] for c in population}),
            unsupported_binding_cases_with_candidates=sum(
                not c["known"] and bool(c["candidates"]) for c in population
            ),
            known_cases=sum(c["known"] for c in population),
            known_retrieval_misses=sum(c["retrieval_miss"] for c in population),
            unknown_definition=lock["unknown_definition"],
            missing_candidate_cases=sum(not c["candidates"] for c in population),
            methods={},
            actual_pln_seconds=raw["seconds"],
            queries=len(raw["queries"]),
            maximum_retained_rebuild_truth_drift=raw["maximum_truth_drift"],
            withdrawals=raw["withdrawals"],
        )
        for method in ("none", "relational", "pln"):
            matrix = features(population, raw, method)
            fit = (
                fit_method(population, matrix)
                if stage == "selection"
                else lock["arms"][arm][method]
            )
            if stage == "selection":
                lock["arms"][arm][method] = fit
                continue
            predicted, unknown, confidence, nll = predictions(population, matrix, fit)
            correct = np.array(
                [correct_binding(p, c) for p, c in zip(predicted, population)]
            )
            outcomes[method] = correct
            accepted = (predicted != -1) & (confidence >= 0.95)
            known = np.array([c["known"] for c in population])
            aliased = np.array([bool(c["candidates"]) for c in population])
            rejected = (predicted == -1) & aliased
            correction = np.array([c["correction"] for c in population])
            contradiction = np.array([c["explicit_negation"] for c in population])
            result["arms"][arm]["methods"][method] = dict(
                accuracy=float(correct.mean()),
                known_accuracy=float(correct[known].mean()) if known.any() else None,
                set_valued_nll=float(nll.mean()),
                correction_cases=int(correction.sum()),
                correction_accuracy=(
                    float(correct[correction].mean()) if correction.any() else None
                ),
                negated_cases=int(contradiction.sum()),
                negated_accuracy=(
                    float(correct[contradiction].mean())
                    if contradiction.any()
                    else None
                ),
                unsupported_binding_precision=(
                    float((~known)[rejected].mean()) if rejected.any() else None
                ),
                unsupported_binding_recall=(
                    float(rejected[~known & aliased].mean())
                    if (~known & aliased).any()
                    else None
                ),
                accepted=int(accepted.sum()),
                accepted_unknowns=int((accepted & ~known).sum()),
                selective_error=(
                    float((~correct)[accepted].mean()) if accepted.any() else None
                ),
                selective_threshold=0.95,
                threshold_scope="Fixed conservative diagnostic, not a separately passed grounding gate",
            )
        if stage == "final":
            for control in ("none", "relational"):
                comparison = grouped_interval(
                    outcomes["pln"],
                    outcomes[control],
                    [c["dialogue"] for c in population],
                    family=4,
                )
                comparison["gate"] = (
                    "PASS"
                    if comparison["adequate"]
                    and comparison["estimate"] >= 0.05
                    and comparison["adjusted"][0] > 0
                    else "FAIL"
                )
                comparison["scope"] = (
                    "Binding correctness including unsupported rejection; not lexical macro sense gate"
                )
                known_mask = np.array([c["known"] for c in population])
                if known_mask.any():
                    comparison["known_binding_only"] = grouped_interval(
                        outcomes["pln"][known_mask],
                        outcomes[control][known_mask],
                        [c["dialogue"] for c in population if c["known"]],
                        family=4,
                    )
                comparison["lexical_quality_gate"] = (
                    "BLOCKED: independent natural lexical relational gold unavailable"
                )
                result["comparisons"][arm + "/" + control] = comparison
    if stage == "selection":
        save(lock_path, lock)
        save("docs/semantic-perception/cycle-7-pln-quality-selection.json", lock)
    else:
        save(root / "pln-quality-results.json", result)
        save("docs/semantic-perception/cycle-7-pln-quality-metrics.json", result)
    print(json.dumps(lock if stage == "selection" else result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["selection", "final"])
    p.add_argument("--root", default=".semantic/cycle-7")
    p.add_argument("--petta", default="/home/purplezky/work/takopi/PeTTa")
    a = p.parse_args()
    run(a.root, a.petta, a.stage)
