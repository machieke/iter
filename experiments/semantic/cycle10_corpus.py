"""Fresh source-disjoint component cohort; full semantic annotation stays blocked."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from perception.contracts import digest
from .cycle4_corpus import save
from .cycle8_aux_corpus import source_rows
from .cycle8_corpus import NearIndex, normalized, previous_contexts, sha

CAPS = {"train": 128, "calibration": 16, "development": 24, "final": 48}
SOURCE_HASHES = {
    "train": "c40a137a1c57f3e2daaf5ebf511eaa1518f9305ffaa3052d46271921a91826f2",
    "dev": "051ee1d057204a5d08ef5502beacdadf191245b5eaf0e29ec2c607cf002c016f",
    "test": "ea673b7ef91e16510d7eb88863d3903e47318dc5653ef361266f27ae3b84723c",
}


def pack(raw):
    text, token_offsets, sentences = "", [], []
    for sentence in raw["sents"]:
        if text:
            text += "\n"
        begin, offsets = len(text), []
        for token in sentence:
            if offsets:
                text += " "
            start = len(text)
            text += token
            offsets.append([start, len(text)])
        token_offsets.append(offsets)
        sentences.append([begin, len(text)])
    source = normalized(raw["title"])
    identifier = "redocred:" + digest(source)
    clusters = []
    for i, cluster in enumerate(raw["vertexSet"]):
        mentions = []
        for mention in cluster:
            a, b = mention["pos"]
            positions = token_offsets[mention["sent_id"]]
            mentions.append(
                dict(
                    start=positions[a][0],
                    end=positions[b - 1][1],
                    sentence=mention["sent_id"],
                    type=mention["type"],
                )
            )
        clusters.append(dict(id=identifier + ":entity:" + str(i), mentions=mentions))
    gold = dict(
        clusters=clusters,
        relations=[
            dict(
                subject=r["h"],
                object=r["t"],
                predicate=r["r"],
                evidence_sentences=r["evidence"],
            )
            for r in raw["labels"]
        ],
    )
    return dict(
        id=identifier, source=source, text=text, sentence_offsets=sentences
    ), gold


def build(root):
    root = Path(root)
    if (root / "component-corpus.json").exists():
        raise FileExistsError(
            "Immutable cohort exists; use a new reproduction directory"
        )
    old = json.loads(Path(".semantic/cycle-8/redocred-corpus.json").read_text())
    index, sources = NearIndex(), set()
    for text in previous_contexts():
        index.add(text)
    for rows in old.values():
        for row in rows:
            index.add(row["text"])
            sources.add(row["source"])
    previous = json.loads(Path(".semantic/cycle-9/component-corpus.json").read_text())
    for rows in previous.values():
        for row in rows:
            index.add(row["text"])
            sources.add(row["source"])
    cycle8_rows = Path(".semantic/cycle-8/rows.jsonl")
    for line in cycle8_rows.open():
        index.add(json.loads(line)["text"])
    groups = defaultdict(list)
    for part in ("train", "dev", "test"):
        path = Path(".semantic/cycle-8/new-sources/re-docred") / (
            part + "_revised.json"
        )
        raws = source_rows(path)
        path.chmod(0o600)
        try:
            if sha(path) != SOURCE_HASHES[part]:
                raise ValueError("Pinned source checksum mismatch")
        finally:
            path.chmod(0)
        for raw in raws:
            split = (
                "train"
                if part == "train"
                else "final"
                if part == "test"
                else (
                    "calibration"
                    if int(digest(["cycle10-component", raw["title"]]), 16) % 2 == 0
                    else "development"
                )
            )
            groups[split].append(raw)
    corpus, labels, manifest, excluded = {}, {}, [], Counter()
    seen = NearIndex()
    for split, cap in CAPS.items():
        corpus[split] = []
        for raw in sorted(
            groups[split], key=lambda r: digest(["cycle10-component", r["title"]])
        ):
            row, gold = pack(raw)
            if row["source"] in sources:
                excluded[split + "_exposed_source"] += 1
                continue
            duplicate = index.match(row["text"]) or seen.match(row["text"])
            if duplicate:
                excluded[split + "_" + duplicate] += 1
                continue
            if len(corpus[split]) == cap:
                excluded[split + "_hash_cap"] += 1
                continue
            sources.add(row["source"])
            seen.add(row["text"])
            row["split"] = split
            if split == "final":
                labels[row["id"]] = gold
            else:
                row["labels"] = gold
            corpus[split].append(row)
            manifest.append(
                dict(
                    id=row["id"],
                    split=split,
                    source_hash=digest(row["source"]),
                    context_hash=digest(normalized(row["text"])),
                )
            )
    save(root / "component-corpus.json", corpus)
    save(root / "component-final-labels.json", labels)
    save(root / "component-manifest.json", manifest)
    lock = dict(
        source="https://github.com/tonytan48/Re-DocRED",
        revision="ccfb54f5ddf5836027c87badda10f6dfc56efaac",
        source_sha256=SOURCE_HASHES,
        prior_cohort_sha256={"cycle8": sha(".semantic/cycle-8/redocred-corpus.json"), "cycle9": sha(".semantic/cycle-9/component-corpus.json")},
        counts={s: len(rows) for s, rows in corpus.items()},
        exclusions=dict(excluded),
        artifacts={
            p.name: sha(p)
            for p in (
                root / "component-corpus.json",
                root / "component-final-labels.json",
                root / "component-manifest.json",
            )
        },
        manifest=manifest,
        annotation_scope="Existing human entity clusters and relations only; no full contextual semantic or independently reviewed query gold",
        full_semantic_gate="BLOCKED_ANNOTATION",
        independent_reviewed_messages=0,
        independent_reviewed_sequences=0,
        deduplication="Source title, normalized full text, five-token Jaccard >= .8 against earlier contexts and across this cohort",
        license="MIT repository; Wikipedia/Wikidata text and provenance remain outside Git",
    )
    save(root / "component-data-lock.json", lock)
    (root / "component-final-labels.json").chmod(0)
    print(
        json.dumps(
            {
                k: lock[k]
                for k in ("counts", "exclusions", "artifacts", "full_semantic_gate")
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".semantic/cycle-10")
    build(parser.parse_args().root)
