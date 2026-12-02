"""Selected-template auxiliary inference; WiC holdout labels remain sealed."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from perception.candidate import Candidate, CandidateRequest, LocalCandidateScorer
from perception.contracts import digest

from .cycle3_metrics import binary_metrics
from .cycle4_corpus import save
from .cycle5_calibrate import predict
from .cycle5_visibility import PAIRS
from .cycle6_corpus import sha
from .cycle6_primary import fit_logistic, tokens
from .cycle6_resources import check_lease


def scorer(root, model):
    deadline, lease = check_lease(root)
    lock = json.loads((root / "candidate-selection.json").read_text())
    return LocalCandidateScorer(
        root / "models" / str(model),
        template=lock["models"][str(model)]["template"],
        kind="nli" if model == 1 else "relevance",
        threads=4,
        batch_size=32,
        cache_size=0,
        inference_deadline=deadline,
        heartbeat=lease,
    )


def infer(root):
    root = Path(root)
    summary = json.loads((root / "wic-summary.json").read_text())
    if sha(root / "wic-corpus.json") != summary["corpus_sha256"]:
        raise ValueError("WiC corpus identity changed")
    corpus = json.loads((root / "wic-corpus.json").read_text())
    rows = [r for s in ("train", "calibration", "final") for r in corpus[s]]
    for model in (0, 1):
        backend = scorer(root, model)
        requests = [
            CandidateRequest(
                r["id"],
                r["text"],
                r["start"],
                r["end"],
                r["surface"],
                Candidate(
                    "wic-tsv:definition:" + digest(r["definition"]), r["definition"]
                ),
            )
            for r in rows
        ]
        start = time.perf_counter()
        results = backend.score_batch(requests)
        report = dict(
            corpus_hash=summary["corpus_sha256"],
            scorer_id=backend.scorer_id,
            seconds=time.perf_counter() - start,
            forward_calls=backend.forward_passes,
            rows={
                r["id"]: dict(
                    compatibility=s.compatibility,
                    contradiction=s.contradiction,
                    neutral=s.neutral,
                    truncated=s.truncated,
                    input_hash=s.input_hash,
                )
                for r, s in zip(rows, results)
            },
        )
        save(root / f"wic-scores-{model}.json", report)
        print(json.dumps({k: v for k, v in report.items() if k != "rows"}), flush=True)


def diagnostics(root):
    root = Path(root)
    report = dict(
        scope="Authored development interventions, reused ambiguous words; no independent human validation",
        models={},
    )
    for model in (0, 1):
        backend = scorer(root, model)
        groups, requests = {}, []
        for condition in (
            "suffix",
            "prefix",
            "negation",
            "modality",
            "quotation",
            "attribution",
            "conflicting-clues",
            "correction",
            "distractor",
            "shuffled-context",
            "swapped-definition",
            "long-definition",
            "paraphrase-carrier",
        ):
            begin = len(requests)
            for index, (word, first, second, first_cue, second_cue) in enumerate(PAIRS):
                for sense in (0, 1):
                    cue = (first_cue, second_cue)[sense]
                    if condition == "shuffled-context":
                        cue = PAIRS[(index + 7) % len(PAIRS)][3 + sense]
                    text = (
                        cue + " This is the " + word + "."
                        if condition == "prefix"
                        else word + ": " + cue
                    )
                    if condition == "negation":
                        text = word + ": It is not true that " + cue
                    if condition == "modality":
                        text = word + ": It is possible that " + cue
                    if condition == "quotation":
                        text = word + ': A speaker said, "' + cue + '"'
                    if condition == "attribution":
                        text = word + ": According to a witness, " + cue
                    if condition == "conflicting-clues":
                        text = (
                            word
                            + ": "
                            + cue
                            + " Another source said: "
                            + (second_cue, first_cue)[sense]
                        )
                    if condition == "correction":
                        text = (
                            word
                            + ": "
                            + (second_cue, first_cue)[sense]
                            + " Correction: "
                            + cue
                        )
                    if condition == "distractor":
                        text += " The weather report was unrelated to this discussion."
                    start = text.index(word)
                    for candidate, definition in enumerate((first, second)):
                        if condition == "swapped-definition":
                            definition = (second, first)[candidate]
                        if condition == "long-definition":
                            definition = ". ".join([definition] * 5)
                        if condition == "paraphrase-carrier":
                            definition = "This term denotes " + definition + "."
                        requests.append(
                            CandidateRequest(
                                f"diagnostic:{condition}:{index}:{sense}",
                                text,
                                start,
                                start + len(word),
                                word,
                                Candidate(f"sense:{candidate}", definition),
                            )
                        )
            groups[condition] = (begin, len(requests))
        started = time.perf_counter()
        results = backend.score_batch(requests)
        base = np.array([s.compatibility for s in results])
        if not np.isfinite(base).all():
            raise ValueError("Unexpected over-budget authored diagnostic")
        rng = np.random.default_rng(6)
        order = rng.permutation(len(requests))
        backend.batch_size = 7
        reverse = backend.score_batch([requests[i] for i in order])
        permuted = np.empty(len(requests))
        permuted[order] = [s.compatibility for s in reverse]
        outcomes = {}
        for condition, (start, end) in groups.items():
            score = base[start:end].reshape(len(PAIRS), 2, 2)
            predicted = score.argmax(2)
            reference = np.array(
                [1, 0] if condition == "swapped-definition" else [0, 1]
            )
            reference_valid = condition not in {"shuffled-context", "conflicting-clues"}
            outcomes[condition] = dict(
                authored_reference_agreement=(
                    float((predicted == reference).mean()) if reference_valid else None
                ),
                reference_scope="Unreviewed authored sense reference; swapped definitions reverse candidate IDs. Shuffled/conflicting clues have no asserted unique correct sense.",
                candidate_predictions=predicted.tolist(),
                context_switch_rate=float((predicted[:, 0] != predicted[:, 1]).mean()),
                mean_original_reference_minus_alternative=float(
                    (
                        score[:, 0, 0]
                        - score[:, 0, 1]
                        + score[:, 1, 1]
                        - score[:, 1, 0]
                    ).mean()
                    / 2
                ),
            )
        report["models"][str(model)] = dict(
            scorer_id=backend.scorer_id,
            conditions=outcomes,
            seconds=time.perf_counter() - started,
            uncached_forward_calls=backend.forward_passes,
            order_padding_max_score_difference=float(np.max(abs(base - permuted))),
            order_padding_decision_agreement=float(
                (
                    base.reshape(-1, 2).argmax(1) == permuted.reshape(-1, 2).argmax(1)
                ).mean()
            ),
            paraphrase_scope="Carrier wording only; semantic paraphrase equivalence not independently annotated",
        )
        print(json.dumps(report["models"][str(model)]), flush=True)
    save(root / "candidate-diagnostics.json", report)
    save("docs/semantic-perception/cycle-6-candidate-diagnostics.json", report)


def selection(root):
    root = Path(root)
    corpus = json.loads((root / "wic-corpus.json").read_text())
    report = dict(
        corpus_hash=sha(root / "wic-corpus.json"),
        models={},
        threshold=0.5,
        threshold_selection="Fixed .5; no independent development pool after publisher development is held out",
    )
    rows = corpus["calibration"]
    for model in (0, 1):
        scores = json.loads((root / f"wic-scores-{model}.json").read_text())
        if any(scores["rows"][r["id"]]["compatibility"] is None for r in rows):
            raise ValueError("WiC calibration blocked by incomplete inference")
        x = [[scores["rows"][r["id"]]["compatibility"] or 0.0] for r in rows]
        y = np.array([r["label"] for r in rows], float)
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
        loss, l2, fit = min(fits, key=lambda x: x[:2])
        report["models"][str(model)] = dict(
            fit=fit,
            calibration_nll=loss,
            calibration_observations=len(rows),
            scorer_id=scores["scorer_id"],
        )
    save(root / "wic-selection.json", report)
    save("docs/semantic-perception/cycle-6-wic-selection.json", report)


def final(root):
    from .cycle6_lock import verify_final_locks
    from .cycle6_metrics import ratio_interval

    root = Path(root)
    verify_final_locks(root)
    corpus = json.loads((root / "wic-corpus.json").read_text())
    summary = json.loads((root / "wic-summary.json").read_text())
    if sha(root / "wic-sealed-labels.json") != summary["sealed_sha256"]:
        raise ValueError("WiC auxiliary labels changed")
    labels = json.loads((root / "wic-sealed-labels.json").read_text())
    rows = corpus["final"]
    assert set(labels) == {r["id"] for r in rows}
    y = np.array([labels[r["id"]] for r in rows], bool)
    lock = json.loads((root / "wic-selection.json").read_text())
    report = dict(
        population=len(rows),
        source="WiC-TSV official development, after cross-source overlap exclusion",
        positive=int(y.sum()),
        expression_groups=len({r["expression"] for r in rows}),
        official_test="BLOCKED: unpublished labels",
        methods={},
    )
    for model in (0, 1):
        scores = json.loads((root / f"wic-scores-{model}.json").read_text())
        raw = np.array([scores["rows"][r["id"]]["compatibility"] or 0.0 for r in rows])
        complete = np.array(
            [scores["rows"][r["id"]]["compatibility"] is not None for r in rows]
        )
        p = predict(lock["models"][str(model)]["fit"], raw[:, None])
        correct = ((p >= 0.5) == y) & complete
        nll = -(
            y * np.log(np.maximum(p, 1e-12)) + ~y * np.log(np.maximum(1 - p, 1e-12))
        )
        nll[~complete] = -np.log(1e-12)
        brier = (p - y) ** 2
        brier[~complete] = 1.0
        report["methods"][str(model)] = dict(
            **binary_metrics(raw[complete], y[complete]),
            accuracy=float(correct.mean()),
            nll=float(nll.mean()),
            brier=float(brier.mean()),
            ranking_complete_inputs=int(complete.sum()),
            accuracy_interval=ratio_interval(correct, np.ones(len(rows)), rows),
            inference_seconds=scores["seconds"],
            failed_over_budget=sum(scores["rows"][r["id"]]["truncated"] for r in rows),
        )
    report["lexical_overlap_ranking"] = binary_metrics(
        [
            len(tokens(r["text"]) & tokens(r["definition"]))
            / max(1, len(tokens(r["definition"])))
            for r in rows
        ],
        y,
    )
    save(root / "wic-results.json", report)
    save("docs/semantic-perception/cycle-6-wic-metrics.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["infer", "diagnostics", "selection", "final"])
    p.add_argument("--root", default=".semantic/cycle-6")
    a = p.parse_args()
    dict(infer=infer, diagnostics=diagnostics, selection=selection, final=final)[
        a.stage
    ](a.root)
