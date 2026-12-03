"""Label-blind leakage, annotation coverage and provenance audits."""

import json
from collections import Counter
from pathlib import Path

from perception.contracts import digest

from .cycle4_corpus import save
from .cycle6_corpus import sha
from .cycle8_aux_corpus import prior_index
from .cycle8_corpus import NearIndex, previous_contexts, validate
from .cycle8_data import read


def run(root=".semantic/cycle-8"):
    root = Path(root)
    rows = [json.loads(line) for line in (root / "rows.jsonl").open()]
    validate(rows)
    prior = NearIndex()
    for text in previous_contexts():
        prior.add(text)
    overlaps = Counter(prior.match(r["text"]) for r in rows)
    overlaps.pop(None, None)
    seen = {}
    cross = Counter()
    for r in rows:
        for field in ("document", "expression", "context_hash"):
            key = field, r[field]
            if key in seen and seen[key] != r["split"]:
                cross[field] += 1
            seen[key] = r["split"]
    previous = []
    for cycle in (6, 7):
        previous.extend(
            json.loads(line)
            for line in Path(f".semantic/cycle-{cycle}/rows.jsonl").open()
        )
    old = {
        field: {r[field] for r in previous}
        for field in ("id", "document", "expression")
    }
    exposed = {
        field: sum(r[field] in values for r in rows) for field, values in old.items()
    }
    final = [r for r in rows if r["split"] == "final"]
    exposure = read("training-exposure", root)
    lexical = dict(
        rows=len(rows),
        final_rows=len(final),
        duplicate_ids=len(rows) - len({r["id"] for r in rows}),
        cross_split=dict(cross),
        previous_exact_near_context=dict(overlaps),
        previous_cycle6_7=exposed,
        final_label_fields_present=sum(
            any(k in r for k in ("senses", "gold", "unknown_kind")) for r in final
        ),
        final_expression_positive_training_overlap=sum(
            r["expression"] in exposure["supervised_query_expressions"] for r in final
        ),
        source_group="Normalized author/title work proxy, not verified bibliographic identity",
        context_rule="Normalized exact or five-token Jaccard >= .8; Cycles 3-7 contexts and definitions excluded",
    )
    auxiliary = {}
    prior_aux = prior_index(root)
    combined = NearIndex()
    for name in ("multiwoz", "redocred"):
        corpus = read(name + "-corpus", root)
        counts, duplicate = Counter(), Counter()
        local = NearIndex()
        identifiers = set()
        for split, documents in corpus.items():
            for row in documents:
                text = (
                    row["text"]
                    if name == "redocred"
                    else "\n".join(t["text"] for t in row["turns"])
                )
                counts[split] += 1
                if row["id"] in identifiers:
                    duplicate["identifier"] += 1
                identifiers.add(row["id"])
                for label, index in (
                    ("prior", prior_aux),
                    ("within_corpus", local),
                    ("other_auxiliary", combined),
                ):
                    match = index.match(text)
                    if match:
                        duplicate[label + "_" + match] += 1
                local.add(text)
                if split == "final" and "labels" in row:
                    duplicate["exposed_final_labels"] += 1
        for documents in corpus.values():
            for row in documents:
                combined.add(
                    row["text"]
                    if name == "redocred"
                    else "\n".join(t["text"] for t in row["turns"])
                )
        auxiliary[name] = dict(
            documents=dict(counts),
            overlaps=dict(duplicate),
            corpus_hash=sha(root / (name + "-corpus.json")),
            annotation_contract=read(name + "-summary", root),
        )
    seals = {
        name: oct((root / name).stat().st_mode & 0o777)
        for name in (
            "sealed-final-labels.json",
            "multiwoz-sealed-labels.json",
            "redocred-sealed-labels.json",
        )
    }
    failed = bool(
        overlaps
        or cross
        or any(exposed.values())
        or lexical["duplicate_ids"]
        or lexical["final_label_fields_present"]
        or lexical["final_expression_positive_training_overlap"]
        or any(v["overlaps"] for v in auxiliary.values())
        or any(v != "0o0" for v in seals.values())
    )
    result = dict(
        status="FAIL" if failed else "PASS",
        lexical=lexical,
        auxiliary=auxiliary,
        final_file_modes=seals,
        teacher_training=dict(
            training_id_hash=read("teacher-training", root)["training_id_hash"],
            labels="Cycle 6 train only; no previous calibration/development/final labels",
            prototype_exposure="Offline complete Cycle 6 training inventory; intersection with final gold assessed after release",
            teacher_query_ids_hash=(
                digest(read("teacher-training", root)["query_ids"])
                if "query_ids" in read("teacher-training", root)
                else read("teacher-training", root)["training_id_hash"]
            ),
        ),
        pretrained_exposure="UNKNOWN",
        independent_review_performed=False,
        scope="No final annotation values read by this audit; packaging-derived coverage is public",
    )
    save(root / "leakage-audit.json", result)
    save("docs/semantic-perception/cycle-8-leakage-annotation-audit.json", result)
    if failed:
        raise ValueError("Leakage or sealing audit failed; receipt preserved")


if __name__ == "__main__":
    run()
