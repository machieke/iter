"""Resource-forecast global retrieval plus selected candidate scoring, without alias gating."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from perception.candidate import (
    Candidate,
    CandidateRequest,
    CandidateScore,
    LocalCandidateScorer,
)

from .cycle4_corpus import save
from .cycle4_metrics import balanced_weights
from .cycle5_metrics import labeled
from .cycle6_extract import Data, PairCache
from .cycle6_resources import check_lease


class GlobalData(Data):
    def __init__(self, root, selection, final=False):
        super().__init__(root, final)
        archive = np.load(
            self.root / f"global-top20-{selection['retrieval_model']}.npz"
        )
        if str(archive["input_hash"]) != self.input_hash:
            raise ValueError("Global shortlist cache identity differs")
        self.pairs = [
            (r, int(p))
            for r, candidates in enumerate(archive["top"])
            if self.rows[r]["split"] != "train"
            for p in candidates[: selection["k"]]
            if p >= 0
        ]
        self.pair_rows = defaultdict(list)
        for i, (r, p) in enumerate(self.pairs):
            self.pair_rows[r].append((i, p))


def plan(root):
    root = Path(root)
    if (root / "global-rerank-selection.json").exists():
        raise ValueError("Preserve an existing global reranking forecast")
    shortlists = json.loads((root / "shortlist-selection.json").read_text())[
        "global_retrieval"
    ]
    model = max(
        range(3), key=lambda m: (shortlists[str(m)]["budgets"]["20"]["recall"], -m)
    )
    k = shortlists[str(model)]["selected_k"]
    selection = dict(
        retrieval_model=model,
        k=k,
        selection_rule="Maximum development global Recall@20, model-index tie break; smallest preregistered K meeting development .95 or K=20",
        scope="Exploratory zero-shot global reranking; same selected templates, no new task-label fitting",
        global_dictionary_exhaustive="DEFERRED: 27,025 candidates per observation requires a separate resource tier",
        models={},
    )
    data = GlobalData(root, selection)
    original = Data(root)
    lookup = {pair: j for j, pair in enumerate(original.pairs)}
    templates = json.loads((root / "candidate-selection.json").read_text())
    deadline = (
        json.loads((root / "primary-tier.json").read_text())["deadline_epoch"] - 600
    )
    remaining = max(0.0, deadline - time.time())
    selection["deadline_epoch"] = deadline
    selection["remaining_seconds_at_forecast"] = remaining
    for candidate_model in (0, 1):
        template = templates["models"][str(candidate_model)]["template"]
        cache = PairCache(original, candidate_model, template)
        rates = [
            s["seconds"] / len(s["ids"])
            for p in cache.path.glob("shard-*.json")
            for s in [json.loads(p.read_text())]
        ]
        new = sum(
            pair not in lookup or lookup[pair] not in cache.completed
            for pair in data.pairs
        )
        rate = float(np.quantile(rates, 0.75))
        forecast = 1.25 * rate * new + 30
        permitted = forecast <= remaining
        selection["models"][str(candidate_model)] = dict(
            template=template,
            pairs=len(data.pairs),
            reused_pairs=len(data.pairs) - new,
            new_pairs=new,
            observed_p75_seconds_per_pair=rate,
            safety_factor=1.25,
            forecast_seconds=forecast,
            status="PLANNED" if permitted else "BLOCKED_RESOURCE_FORECAST",
            reason=(
                None
                if permitted
                else "Complete cell forecast exceeds remaining primary tier after verification reserve"
            ),
        )
        if permitted:
            remaining -= forecast
    save(root / "global-rerank-selection.json", selection)
    save("docs/semantic-perception/cycle-6-global-rerank-selection.json", selection)
    print(json.dumps(selection), flush=True)


def infer(root, model):
    root = Path(root)
    selection = json.loads((root / "global-rerank-selection.json").read_text())
    choice = selection["models"][str(model)]
    if choice["status"] != "PLANNED":
        raise ValueError(
            "Global candidate cell was not admitted by the resource forecast"
        )
    data, original = GlobalData(root, selection), Data(root)
    prior = PairCache(original, model, choice["template"])
    cache = PairCache(
        data, model, choice["template"], True, namespace="global-candidate-scores"
    )
    deadline, lease = check_lease(root)
    backend = LocalCandidateScorer(
        root / "models" / str(model),
        template=choice["template"],
        kind="nli" if model == 1 else "relevance",
        batch_size=32,
        threads=4,
        cache_size=0,
        inference_deadline=deadline,
        heartbeat=lease,
    )
    lookup = {pair: i for i, pair in enumerate(original.pairs)}

    def request(i):
        r, p = data.pairs[i]
        row, prototype = data.rows[r], data.inventory[p]
        return CandidateRequest(
            row["id"],
            row["text"],
            row["start"],
            row["end"],
            row["surface"],
            Candidate(prototype["id"], prototype["definition"]),
        )

    reused = [
        i
        for i, pair in enumerate(data.pairs)
        if i not in cache.completed
        and pair in lookup
        and lookup[pair] in prior.completed
    ]
    for start in range(0, len(reused), 256):
        part = reused[start : start + 256]
        results = []
        for i in part:
            r = request(i)
            j = lookup[data.pairs[i]]
            results.append(
                CandidateScore(
                    r.observation_id,
                    r.candidate.concept_id,
                    backend.scorer_id,
                    r.input_hash,
                    float(prior.values[j, 0]) if prior.valid[j] else None,
                    float(prior.values[j, 1]) if prior.valid[j] else None,
                    float(prior.values[j, 2]) if prior.valid[j] else None,
                    truncated=not bool(prior.valid[j]),
                )
            )
        cache.put(part, results, 0.0)
    pending = [i for i in range(len(data.pairs)) if i not in cache.completed]
    pending.sort(
        key=lambda i: (
            len(data.rows[data.pairs[i][0]]["text"])
            + len(data.inventory[data.pairs[i][1]]["definition"]),
            i,
        )
    )
    for start in range(0, len(pending), 256):
        check_lease(root)
        part = pending[start : start + 256]
        begin = time.perf_counter()
        result = backend.score_batch([request(i) for i in part])
        elapsed = time.perf_counter() - begin
        cache.put(part, result, elapsed)
        print(
            json.dumps(
                dict(
                    model=model,
                    completed=len(cache.completed),
                    expected=len(data.pairs),
                    seconds=elapsed,
                )
            ),
            flush=True,
        )
    save(
        root / f"global-rerank-inference-{model}.json",
        dict(
            status="COMPLETED",
            scorer_id=backend.scorer_id,
            completed_pairs=len(cache.completed),
            failed_over_budget=int((~cache.valid).sum()),
            reused_pairs=len(reused),
            new_pairs=len(pending),
            forward_calls=backend.forward_passes,
            target_query_encoders=1,
            candidate_model_calls="Additional cross-encoder, independent of dictionary retrieval encoder",
        ),
    )


def evaluate(root):
    root = Path(root)
    selection = json.loads((root / "global-rerank-selection.json").read_text())
    data = GlobalData(root, selection, True)
    indices = [i for i, r in enumerate(data.rows) if r["split"] == "final"]
    rows = labeled([data.rows[i] for i in indices], data.inventory)
    known = np.array([bool(r["targets"]) for r in rows])
    weights, groups = balanced_weights(rows, known)
    report = dict(
        retrieval_model=selection["retrieval_model"],
        k=selection["k"],
        population=len(rows),
        known=int(known.sum()),
        macro_groups=groups,
        aliases_used=False,
        target_query_encoders=1,
        methods={},
        scope="Global shortlist reranking, not global exhaustive candidate scoring; no open-set calibration claim in this exploratory arm",
    )
    for model in (0, 1):
        choice = selection["models"][str(model)]
        receipt = root / f"global-rerank-inference-{model}.json"
        if not receipt.exists():
            report["methods"][str(model)] = dict(
                status=(
                    choice["status"]
                    if choice["status"] != "PLANNED"
                    else "BLOCKED_INCOMPLETE_INFERENCE"
                ),
                reason=choice["reason"],
            )
            continue
        cache = PairCache(
            data, model, choice["template"], namespace="global-candidate-scores"
        )
        if len(cache.completed) != len(data.pairs):
            raise ValueError(
                "Incomplete global cache cannot become a smaller final sample"
            )
        correct, reciprocal, recalls, failures = [], [], [], 0
        for row_id, row in zip(indices, rows):
            pairs = data.pair_rows[row_id]
            recalls.append(
                any(data.inventory[p]["id"] in row["targets"] for j, p in pairs)
            )
            complete = all(cache.valid[j] for j, p in pairs)
            failures += not complete
            pairs = (
                sorted(
                    pairs,
                    key=lambda jp: (
                        -cache.values[jp[0], 0],
                        data.inventory[jp[1]]["id"],
                    ),
                )
                if complete
                else []
            )
            rank = min(
                (
                    n + 1
                    for n, (j, p) in enumerate(pairs)
                    if data.inventory[p]["id"] in row["targets"]
                ),
                default=np.inf,
            )
            correct.append(rank == 1)
            reciprocal.append(1 / rank)
        correct, reciprocal = np.array(correct), np.array(reciprocal)
        report["methods"][str(model)] = dict(
            status="COMPLETED",
            known_micro=float(correct[known].mean()),
            known_macro=float(correct @ weights),
            known_mrr=float(reciprocal[known].mean()),
            known_retrieval_recall=float(np.array(recalls)[known].mean()),
            failed_observations=failures,
            inference=json.loads(receipt.read_text()),
        )
    save(root / "global-rerank-results.json", report)
    save("docs/semantic-perception/cycle-6-global-rerank-metrics.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["plan", "infer", "final"])
    p.add_argument("--root", default=".semantic/cycle-6")
    p.add_argument("--model", type=int, choices=[0, 1])
    a = p.parse_args()
    if a.stage == "infer":
        infer(a.root, a.model)
    elif a.stage == "plan":
        plan(a.root)
    else:
        evaluate(a.root)
