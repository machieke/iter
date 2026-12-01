"""Text-only leakage and exposure audit; no sealed labels or model scores."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from nltk.stem import PorterStemmer

from perception.contracts import digest

from .cycle3_corpus import bucket, normalized, shingles
from .cycle4_corpus import load, save


def run(root, previous):
    root, previous = Path(root), Path(previous)
    rows, inventory = load(root)
    contexts = {r["context_id"]: r for r in rows}
    partitions = defaultdict(list)
    for r in contexts.values():
        partitions[r["split"]].append(r)
    report = dict(
        final_labels_opened=False,
        pretraining_exposure="unknown",
        partitions={},
        overlaps={},
        definition_text_matches=0,
    )
    stemmer = PorterStemmer()
    train = [r for r in rows if r["split"] == "train"]
    expressions = {r["expression"] for r in train}
    surfaces = {r["text"][r["start"] : r["end"]].casefold() for r in train}
    stems = {stemmer.stem(e) for e in expressions}
    aliases = {a for p in inventory for a in p["aliases"]}
    reserved_aliases = {a for a in aliases if bucket(a, 37) == 0}
    report["withheld_expression_alias_exposure"] = dict(
        inventory_aliases=len(aliases),
        reserved_aliases_retained=len(reserved_aliases),
        final_reserved_expression_mentions_with_alias=sum(
            r["split"] == "evaluation" and r["expression"] in reserved_aliases
            for r in rows
        ),
        interpretation="Expression withholding removes annotated alignment targets; WordNet synonym aliases can still expose that expression. This is not a clean entirely-unseen-lexeme benchmark.",
    )
    for split in ("train", "development", "calibration", "evaluation"):
        selected = [r for r in rows if r["split"] == split]
        report["partitions"][split] = dict(
            mentions=len(selected),
            contexts=len(partitions[split]),
            expression_seen_in_training=sum(
                r["expression"] in expressions for r in selected
            ),
            surface_seen_in_training=sum(
                r["text"][r["start"] : r["end"]].casefold() in surfaces
                for r in selected
            ),
            stem_seen_in_training=sum(
                stemmer.stem(r["expression"]) in stems for r in selected
            ),
            alias_in_inventory=sum(r["expression"] in aliases for r in selected),
            surface_differs_from_annotation_lemma=sum(
                r["text"][r["start"] : r["end"]].casefold() != r["expression"]
                for r in selected
            ),
            multiword=sum(" " in r["expression"] for r in selected),
        )
    names = list(partitions)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            report["overlaps"][a + ":" + b] = dict(
                documents=len(
                    {r["document"] for r in partitions[a]}
                    & {r["document"] for r in partitions[b]}
                ),
                normalized_contexts=len(
                    {normalized(r["text"]) for r in partitions[a]}
                    & {normalized(r["text"]) for r in partitions[b]}
                ),
            )
    final_texts = {normalized(r["text"]) for r in partitions["evaluation"]}
    old = [json.loads(line) for line in (previous / "rows.jsonl").open()]
    report["previous_inspected_context_overlap"] = len(
        final_texts & {normalized(r["text"]) for r in old if r["split"] != "train"}
    )
    report["definition_text_matches"] = len(
        final_texts & {normalized(p["text"]) for p in inventory}
    )
    # Audit WiC against every already constructed WSD context and independent
    # definition, then earlier WiC partitions. Exclude both sides of any near pair.
    inverted, sets = defaultdict(set), []

    def candidates(text):
        value = shingles(normalized(text))
        matches = set().union(*(inverted[s] for s in value))
        duplicate = any(
            len(value & sets[j]) / len(value | sets[j]) >= 0.8 for j in matches
        )
        return value, duplicate

    def add(value):
        index = len(sets)
        sets.append(value)
        for s in value:
            inverted[s].add(index)

    for text in sorted(
        {r["text"] for r in contexts.values()} | {p["text"] for p in inventory}
    ):
        add(shingles(normalized(text)))
    wic = json.loads((root / "wic-rows.json").read_text())
    pairs = defaultdict(list)
    for row in wic:
        pairs[row["pair_id"]].append(row)
    excluded = []
    priority = {"development": 0, "calibration": 1, "evaluation": 2}
    for key in sorted(pairs, key=lambda k: (priority[pairs[k][0]["split"]], k)):
        checks = [candidates(row["text"]) for row in pairs[key]]
        if any(duplicate for _, duplicate in checks):
            excluded.append(key)
        else:
            for value, _ in checks:
                add(value)
    near = dict(
        excluded_pairs=excluded,
        criterion="normalized token five-shingle Jaccard >= .8 against WSD/definitions/earlier WiC pairs",
        labels_used=False,
        counts=dict(Counter(pairs[k][0]["split"] for k in excluded)),
        remaining_pair_counts=dict(
            Counter(pair[0]["split"] for k, pair in pairs.items() if k not in excluded)
        ),
    )
    save(root / "wic-near-exclusions.json", near)
    report["wic_near_duplicates"] = near
    report["incidental_exposure"] = (
        "Withheld labeled mentions are removed from alignment targets; their text can remain as context for other training mentions. Semantic withholding is not a claim of lexical non-exposure."
    )
    report["audit_id"] = "cycle4-audit:" + digest(report)
    save(root / "leakage-audit.json", report)
    print(
        json.dumps(
            dict(
                overlaps=report["overlaps"],
                wic_near_counts=near["counts"],
                wic_remaining=near["remaining_pair_counts"],
            )
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-4")
    p.add_argument("--previous", default=".semantic/cycle-3")
    args = p.parse_args()
    run(args.root, args.previous)
