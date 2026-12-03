"""Actual AtomSpace component ablations with held-back human entity/relation labels.

Re-DocRED does not annotate this pipeline's contextual predicates. Automatic
Wikidata relation outputs are unsupported and count as missed outputs, not as
evidence that contextual graph quality was independently measured.
"""

import argparse
import json
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from perception.atom_lattice import LatticeExtractor, occurrence, occurrence_atoms
from perception.atom_pipeline import AtomPipeline, expression, seed_atoms
from perception.atomspace import AtomSpace, canonical, identity, variable as V
from perception.contracts import Message
from perception.scheduling import Budget
from .cycle4_corpus import save
from .cycle8_corpus import sha

ARMS = {
    "A": ("whole", False, 2),
    "B": ("fixed", False, 2),
    "C": ("syntactic", False, 2),
    "D": ("syntactic", False, 2),
    "E": ("hierarchical", False, 3),
    "F": ("hierarchical", True, 3),
    "G": ("hierarchical", True, 4),
}


def sets(gold):
    spans, cluster_for = set(), defaultdict(set)
    for ci, cluster in enumerate(gold["clusters"]):
        for mention in cluster["mentions"]:
            span = (mention["start"], mention["end"])
            spans.add(span)
            cluster_for[span].add(ci)
    pairs = {
        tuple(sorted((a, b)))
        for a, b in combinations(sorted(spans), 2)
        if cluster_for[a] & cluster_for[b]
    }
    relations = {(r["subject"], r["predicate"], r["object"]) for r in gold["relations"]}
    return spans, cluster_for, pairs, relations


def prf(predicted, gold):
    tp = len(predicted & gold)
    p = tp / len(predicted) if predicted else 0.0
    r = tp / len(gold) if gold else 0.0
    return dict(
        tp=tp,
        predicted=len(predicted),
        gold=len(gold),
        precision=p,
        recall=r,
        f1=2 * p * r / (p + r) if p + r else 0.0,
    )


def score(space, gold, oracle_kind=None):
    gold_spans, clusters, gold_pairs, gold_relations = sets(gold)
    occurrences = {
        a[1]: tuple(a[3][0]) for a in space.atoms("Occurrence") if len(a[3]) == 1
    }
    annotations = space.atoms("Annotation")
    selected = {
        a[1]
        for a in annotations
        if a[2]
        in {
            "NOUN",
            "PROPN",
            "PRON",
            "ENTITY",
            "NOUN_PHRASE",
            "KNOWLEDGE_ALIAS",
            "GOLD_SPAN",
            "DISCOURSE",
            "WINDOW",
        }
    }
    if oracle_kind in {"gold-span", "gold-atom"}:
        selected = {a[1] for a in annotations if a[2] == "GOLD_SPAN"}
    predicted = {occurrences[k] for k in selected if k in occurrences}
    refs = defaultdict(set)
    references = space.atoms("Reference")
    replaced = (
        {a[1] for a in references if a[3] == "GOLD_ORACLE"}
        if oracle_kind == "gold-referent"
        else set()
    )
    for atom in references:
        if atom[1] in replaced and atom[3] != "GOLD_ORACLE":
            continue
        if atom[1] in selected and atom[1] in occurrences:
            refs[occurrences[atom[1]]].add(atom[2])
    pairs = {
        tuple(sorted((a, b)))
        for a, b in combinations(sorted(predicted), 2)
        if refs[a] & refs[b]
    }
    reference_gold = defaultdict(set)
    for span, ids in refs.items():
        for ref in ids:
            reference_gold[ref] |= clusters[span]
    relations = set()
    for prop in space.atoms("Proposition"):
        expr = prop[3]
        if expr[1].startswith("predicate:wd:"):
            roles = {a[1]: a[2] for a in expr[2:]}
            for h in reference_gold[roles["subject"]]:
                for t in reference_gold[roles["object"]]:
                    relations.add((h, expr[1].split(":", 2)[2], t))
    covered = {ci for span in predicted for ci in clusters[span]}
    candidate_coverage = sum(
        h in covered and t in covered for h, _, t in gold_relations
    )
    overlap = sum(
        any(max(a, c) < min(b, d) for c, d in predicted) for a, b in gold_spans
    )
    tokens = sum(b - a for a, b in predicted)
    unknown = sum(
        a[2] == "EVIDENCE_SUFFICIENCY" and a[3] == "UNKNOWN"
        for a in space.atoms("Indicator")
    )
    return dict(
        span=prf(predicted, gold_spans),
        coreference=prf(pairs, gold_pairs),
        relation=prf(relations, gold_relations),
        gold_mentions_with_any_overlap=overlap,
        relation_endpoint_coverage=candidate_coverage,
        predicted_span_characters_with_overlap=tokens,
        unknown_referents=unknown,
        false_coreference_pairs=len(pairs - gold_pairs),
        missed_coreference_pairs=len(gold_pairs - pairs),
        nesting_edges=len(space.atoms("Contains")),
        actual_assertions=len(space.atoms("Assertion")),
        actual_atoms=space.stats(),
        independent_full_graph_gold=False,
        wikidata_automatic_relation_support="UNSUPPORTED"
        if not relations
        else "ORACLE_SUBSTITUTION",
    )


class GoldSpanExtractor:
    """Explicit substitution of gold entity spans, retaining input-derived predicate heads."""

    def __init__(self, base, gold):
        self.base, self.gold, self.model = base, gold, "human-span-oracle+" + base.model

    def cheap(self, message):
        return self.base.cheap(message)

    def extract(self, message, mode="hierarchical", aliases=()):
        doc, automatic, _, _ = self.base.extract(message, mode, aliases)
        rows = {r["id"]: r for r in automatic if set(r["kinds"]) & {"VERB", "AUX"}}
        for cluster in self.gold["clusters"]:
            for mention in cluster["mentions"]:
                span = doc.char_span(
                    mention["start"], mention["end"], alignment_mode="expand"
                )
                row = occurrence(
                    message,
                    [[mention["start"], mention["end"]]],
                    ["GOLD_SPAN"],
                    span.root.i if span else None,
                )
                rows[row["id"]] = row
        return (
            doc,
            list(rows.values()),
            [],
            dict(oracle="human entity spans; automatic verb heads", retained=len(rows)),
        )


def oracle(space, message, gold, kind):
    """Explicit oracle interventions, isolated from automatic arms and input files."""
    additions = []
    available = defaultdict(list)
    actual_occurrences = {
        tuple(a[3][0]): a[1] for a in space.atoms("Occurrence") if len(a[3]) == 1
    }
    actual_references = defaultdict(list)
    for a in space.atoms("Reference"):
        actual_references[a[1]].append(a[2])
    for ci, cluster in enumerate(gold["clusters"]):
        ref = identity("oracle-referent", message.conversation_id, ci)
        for mention in cluster["mentions"]:
            span = (mention["start"], mention["end"])
            row = occurrence(message, [span], ["GOLD_SPAN"])
            if kind in {"gold-span", "gold-atom"}:
                additions += occurrence_atoms(row, "human-annotation-oracle")
            if kind in {"gold-referent", "gold-atom"} and (
                kind == "gold-atom" or span in actual_occurrences
            ):
                # Use a separate oracle relation instead of rewriting historical automatic references.
                additions += [
                    ["Referent", ref, message.conversation_id, str(ci), "GOLD_ORACLE"],
                    ["Reference", row["id"], ref, "GOLD_ORACLE", message.message_id],
                ]
            if kind == "gold-atom":
                available[ci].append(ref)
            elif span in actual_occurrences:
                available[ci] += actual_references[actual_occurrences[span]]
    if kind in {"gold-relation", "gold-atom"}:
        for item in gold["relations"]:
            h, t = item["subject"], item["object"]
            if not available[h] or not available[t]:
                continue
            predicate = "wd:" + item["predicate"]
            expr = expression(
                predicate,
                subject=sorted(set(available[h]))[0],
                object=sorted(set(available[t]))[0],
            )
            prop = identity("oracle-proposition", message.message_id, expr)
            aid, eid = (
                identity("oracle-assertion", prop),
                identity("oracle-evidence", prop),
            )
            additions += [
                [
                    "Predicate",
                    "predicate:" + predicate,
                    1,
                    ["Roles", "subject", "object"],
                    "ORACLE_CONTEXTUAL_ONLY",
                ],
                ["Proposition", prop, message.message_id, expr],
                [
                    "Assertion",
                    aid,
                    message.message_id,
                    prop,
                    "human-annotation",
                    "UNKNOWN",
                    "UNKNOWN",
                    "UNKNOWN",
                    "UNKNOWN",
                    "UNKNOWN",
                ],
                ["Evidence", eid, message.message_id, "human-annotation"],
                [
                    "Support",
                    eid,
                    aid,
                    message.message_id,
                    message.message_id,
                    "HUMAN_COMPONENT_ANNOTATION",
                ],
                ["Active", eid],
            ]
    # Native delta bound is preserved for unusually dense documents.
    unique = sorted({canonical(a): a for a in additions}.values(), key=canonical)
    for i in range(0, len(unique), 1000):
        space.apply(
            identity("oracle", message.message_id, kind, i), unique[i : i + 1000]
        )


def query_diagnostic(space, gold, message):
    """Generated questions from human facts; these are not independently reviewed QA."""
    triples = sorted(
        {(r["subject"], r["predicate"], r["object"]) for r in gold["relations"]}
    )
    paths = [
        (a, p, b, q, c)
        for a, p, b in triples
        for x, q, c in triples
        if b == x and a != c
    ][:16]
    correct = 0
    for a, p, b, q, c in paths:
        ra, rb, rc = [
            identity("oracle-referent", message.conversation_id, i) for i in (a, b, c)
        ]
        pattern = [
            ",",
            [
                "Proposition",
                V("p1"),
                message.message_id,
                expression("wd:" + p, subject=ra, object=V("middle")),
            ],
            [
                "Proposition",
                V("p2"),
                message.message_id,
                expression("wd:" + q, subject=V("middle"), object=V("end")),
            ],
        ]
        answers = space.query(pattern, [V("middle"), V("end")])
        correct += int([rb, rc] in answers)
    return dict(
        generated_questions=len(paths),
        correct=correct,
        annotation_scope="Gold-atom component path readback, not independent downstream utility",
    )


def intervals(rows, baseline, arm, key):
    paired = {r["id"]: {} for r in rows}
    for row in rows:
        if row["arm"] in {baseline, arm}:
            paired[row["id"]][row["arm"]] = row["metrics"][key]["f1"]
    diffs = np.array(
        [v[arm] - v[baseline] for v in paired.values() if baseline in v and arm in v]
    )
    if len(diffs) < 20:
        return dict(
            status="INCONCLUSIVE",
            groups=len(diffs),
            mean=float(diffs.mean()) if len(diffs) else None,
        )
    samples = (
        np.random.default_rng(7).choice(diffs, (2000, len(diffs)), replace=True).mean(1)
    )
    alpha = 0.05 / 7
    return dict(
        status="COMPONENT_DIAGNOSTIC",
        groups=len(diffs),
        mean=float(diffs.mean()),
        lower=float(np.quantile(samples, alpha / 2)),
        upper=float(np.quantile(samples, 1 - alpha / 2)),
        family=7,
        seed=7,
        replicates=2000,
    )


def run(root, output, split, runtime):
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError("Immutable evaluation exists")
    output.mkdir(parents=True)
    lock = json.loads((root / "component-data-lock.json").read_text())
    if (
        sha(root / "component-corpus.json")
        != lock["artifacts"]["component-corpus.json"]
    ):
        raise ValueError("Cohort identity mismatch")
    corpus = json.loads((root / "component-corpus.json").read_text())
    if split == "final":
        selection = Path("docs/semantic-perception/cycle-9-selection.json")
        # Refuse final label access unless selection and implementation are already committed.
        import subprocess

        subprocess.check_call(
            ["git", "ls-files", "--error-unmatch", str(selection)],
            stdout=subprocess.DEVNULL,
        )
        if subprocess.check_output(
            [
                "git",
                "status",
                "--porcelain",
                "--",
                str(selection),
                "perception",
                "experiments/semantic/cycle9_evaluate.py",
            ],
            text=True,
        ).strip():
            raise ValueError("Commit implementation and selection before final labels")
        sealed = root / "component-final-labels.json"
        sealed.chmod(0o600)
        try:
            if sha(sealed) != lock["artifacts"][sealed.name]:
                raise ValueError("Held-back labels changed")
            labels = json.loads(sealed.read_text())
        finally:
            sealed.chmod(0)
    else:
        labels = {r["id"]: r["labels"] for r in corpus[split]}
    extractor = LatticeExtractor()
    results = []
    for number, row in enumerate(corpus[split]):
        message = Message(
            row["id"],
            "redocred",
            "component-source",
            "2026-12-03T00:00:00Z",
            row["text"],
            row["id"],
        )
        gold = labels[row["id"]]
        for arm, (mode, feedback, stage) in ARMS.items():
            directory = output / "stores" / (str(number) + "-" + arm)
            started = time.perf_counter()
            with AtomSpace(directory, runtime) as space:
                space.apply("seed", seed_atoms())
                pipeline = AtomPipeline(space, extractor, mode=mode, feedback=feedback)
                error = None
                try:
                    receipts = pipeline.run(message, Budget(60, 5), stage)
                except Exception as failure:
                    error = type(failure).__name__ + ": " + str(failure)
                    receipts = []
                metrics = score(space, gold)
                record = dict(
                    id=row["id"],
                    arm=arm,
                    metrics=metrics,
                    seconds=time.perf_counter() - started,
                    stages=receipts,
                    failure=error,
                    neural_vectors_used_for_graph=False,
                )
                results.append(record)
                # Journal is the immutable actual-runtime execution receipt; raw source stays private.
                save(output / (str(number) + "-" + arm + ".json"), record)
        # Isolated oracle substitutions, with the same automatic E backend for non-oracle stages.
        for kind in ("gold-span", "gold-referent", "gold-relation", "gold-atom"):
            with AtomSpace(
                output / "stores" / (str(number) + "-" + kind), runtime
            ) as space:
                space.apply("seed", seed_atoms())
                chosen = (
                    GoldSpanExtractor(extractor, gold)
                    if kind == "gold-span"
                    else extractor
                )
                pipeline = AtomPipeline(
                    space, chosen, mode="hierarchical", feedback=False
                )
                if kind != "gold-atom":
                    pipeline.run(message, Budget(60, 5), 2)
                else:
                    pipeline.run(message, Budget(60, 1), 0)
                oracle(space, message, gold, kind)
                metrics = score(space, gold, kind)
                record = dict(
                    id=row["id"],
                    arm=kind,
                    metrics=metrics,
                    failure=None,
                    query=query_diagnostic(space, gold, message)
                    if kind == "gold-atom"
                    else None,
                )
                results.append(record)
                save(output / (str(number) + "-" + kind + ".json"), record)
        if number % 8 == 0:
            print(
                json.dumps(dict(completed_documents=number + 1, split=split)),
                flush=True,
            )
    summary = {}
    for arm in [*ARMS, "gold-span", "gold-referent", "gold-relation", "gold-atom"]:
        selected = [r for r in results if r["arm"] == arm]
        summary[arm] = dict(
            documents=len(selected),
            failures=sum(bool(r["failure"]) for r in selected),
            **{
                k: dict(
                    macro_f1=float(np.mean([r["metrics"][k]["f1"] for r in selected])),
                    tp=sum(r["metrics"][k]["tp"] for r in selected),
                    predicted=sum(r["metrics"][k]["predicted"] for r in selected),
                    gold=sum(r["metrics"][k]["gold"] for r in selected),
                )
                for k in ("span", "coreference", "relation")
            },
        )
    baseline = max(
        "ABCD", key=lambda a: (summary[a]["span"]["macro_f1"], -"ABCD".index(a))
    )
    if split == "final":
        baseline = json.loads(
            Path("docs/semantic-perception/cycle-9-selection.json").read_text()
        )["component_baseline"]
    result = dict(
        split=split,
        summary=summary,
        component_baseline=baseline,
        intervals={
            arm: intervals(results, baseline, arm, "span")
            for arm in ("D", "E", "F", "G")
        },
        full_semantic_gates={
            gate: "BLOCKED_ANNOTATION"
            for gate in (
                "graph_f1",
                "query_accuracy",
                "late_graph_noninferiority",
                "feedback",
                "incremental",
                "anytime",
            )
        },
        independent_reviewed_messages=0,
        independent_reviewed_sequences=0,
        neural_graph_coupling="NONE: vectors are typed views; this conservative parser does not use vector scores to choose relationships",
        current_iter_baseline="No contextual atoms with optional feature disabled; no independent semantic score available",
        oracle_query=dict(
            questions=sum(
                r["query"]["generated_questions"] for r in results if r.get("query")
            ),
            correct=sum(r["query"]["correct"] for r in results if r.get("query")),
        ),
        rows=results,
    )
    save(output / "results.json", result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "split",
                    "summary",
                    "component_baseline",
                    "full_semantic_gates",
                    "oracle_query",
                )
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".semantic/cycle-9")
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=["development", "final"], required=True)
    parser.add_argument("--runtime", default="/tmp/iter-cycle5-petta-clean-akvg6w11")
    args = parser.parse_args()
    run(args.root, args.output, args.split, args.runtime)
