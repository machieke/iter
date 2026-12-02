"""Authored development diagnostics for pinned candidate classifiers; no final labels."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from perception.candidate import Candidate, CandidateRequest, LocalCandidateScorer

from .cycle4_corpus import save
from .cycle5_visibility import PAIRS
from .cycle6_resources import check_lease


def fixtures():
    rows = []
    for expression, d0, d1, clue0, clue1 in PAIRS:
        for sense, clue in enumerate((clue0, clue1)):
            opposite = (clue1, clue0)[sense]
            contexts = {
                "suffix": f"The word is {expression}. {clue}",
                "prefix": f"{clue} The word is {expression}.",
                "irrelevant": f"The word is {expression}. The room was painted yesterday.",
                "neutral": f"The word is {expression}.",
                "negated": f"The word is {expression}. It is not the following interpretation: {opposite} Instead: {clue}",
                "correction": f"The word is {expression}. Initially: {opposite} Correction: {clue}",
                "quoted": f"The word is {expression}. A speaker said, {json.dumps(clue)}",
                "modal": f"The word is {expression}. Perhaps this is intended: {clue}",
            }
            for kind, text in contexts.items():
                start = text.index(expression)
                rows.append(
                    dict(
                        id=f"diagnostic:{expression}:{sense}:{kind}",
                        expression=expression,
                        text=text,
                        start=start,
                        end=start + len(expression),
                        gold=None if kind in {"irrelevant", "neutral"} else sense,
                        intended=sense,
                        kind=kind,
                        definitions=[d0, d1],
                    )
                )
    return rows


def run(root, model):
    root = Path(root)
    deadline, lease = check_lease(root)
    rows = fixtures()
    report = {}
    for template in ("json", "meaning"):
        scorer = LocalCandidateScorer(
            root / "models" / str(model),
            template=template,
            kind="nli" if model == 1 else "relevance",
            batch_size=16,
            threads=4,
            inference_deadline=deadline,
            heartbeat=lease,
        )
        requests = [
            CandidateRequest(
                r["id"],
                r["text"],
                r["start"],
                r["end"],
                r["expression"],
                Candidate(f"{r['expression']}:{i}", d),
            )
            for r in rows
            for i, d in enumerate(r["definitions"])
        ]
        started = time.perf_counter()
        scores = scorer.score_batch(requests)
        seconds = time.perf_counter() - started
        values = np.array([s.compatibility for s in scores], dtype=float).reshape(-1, 2)
        grouped = {}
        for kind in sorted({r["kind"] for r in rows}):
            ids = [i for i, r in enumerate(rows) if r["kind"] == kind]
            grouped[kind] = dict(
                n=len(ids),
                paired_accuracy=(
                    float(np.mean([values[i].argmax() == rows[i]["gold"] for i in ids]))
                    if kind not in {"neutral", "irrelevant"}
                    else None
                ),
                intended_margin=float(
                    np.mean(
                        [
                            values[i, rows[i]["intended"]]
                            - values[i, 1 - rows[i]["intended"]]
                            for i in ids
                        ]
                    )
                ),
            )
        # Exact order/cache parity, Unicode occurrence validation and explicit over-budget result.
        again = scorer.score_batch(list(reversed(requests[:8])))
        parity = max(
            abs(a.compatibility - b.compatibility)
            for a, b in zip(again, reversed(scores[:8]))
        )
        long = CandidateRequest(
            "over-budget",
            "word " * 1000,
            0,
            4,
            "word",
            Candidate("c", "a lexical item"),
        )
        rejected = scorer.score_batch([long])[0]
        assert parity == 0 and rejected.truncated and rejected.compatibility is None
        report[template] = dict(
            capabilities=scorer.capabilities(),
            scorer_id=scorer.scorer_id,
            requests=len(requests),
            seconds=seconds,
            pairs_per_second=len(requests) / seconds,
            forward_calls=scorer.forward_passes,
            cache_reversed_order_max_error=parity,
            over_budget_rejected=True,
            by_intervention=grouped,
            scope="Reused authored Cycle 5 expressions in new carriers; development diagnostics, no independent human review",
            scores=[
                dict(
                    observation_id=s.observation_id,
                    concept_id=s.concept_id,
                    compatibility=s.compatibility,
                    contradiction=s.contradiction,
                    neutral=s.neutral,
                    input_hash=s.input_hash,
                )
                for s in scores
            ],
        )
        save(root / f"screen-{model}.json", report)
        print(model, template, seconds, grouped["suffix"], flush=True)
    save(root / f"screen-{model}.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-6")
    p.add_argument("--model", type=int, required=True)
    a = p.parse_args()
    run(a.root, a.model)
