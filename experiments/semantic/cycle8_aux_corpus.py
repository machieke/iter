"""Independent Re-DocRED and MultiWOZ 2.2 packaging with sealed annotations."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from perception.contracts import digest

from .cycle4_corpus import save
from .cycle7_aux_corpus import pack_dialogue as pack_sgd
from .cycle8_corpus import NearIndex, normalized, previous_contexts, sha


def source_rows(path):
    path.chmod(0o600)
    try:
        return json.loads(path.read_text())
    finally:
        path.chmod(0)


def prior_index(root):
    index = NearIndex()
    for text in previous_contexts():
        index.add(text)
    for line in (root / "rows.jsonl").open():
        index.add(json.loads(line)["text"])
    for cycle in (6, 7):
        path = Path(f".semantic/cycle-{cycle}/sgd-corpus.json")
        for rows in json.loads(path.read_text()).values():
            for d in rows:
                index.add("\n".join(t["text"] for t in d["turns"]))
    return index


def write_corpus(root, name, corpus, labels, manifest, metadata):
    save(root / (name + "-corpus.json"), corpus)
    sealed = root / (name + "-sealed-labels.json")
    if sealed.exists():
        sealed.chmod(0o600)
    save(sealed, labels)
    save(root / (name + "-manifest.json"), manifest)
    metadata.update(
        corpus_sha256=sha(root / (name + "-corpus.json")),
        labels_sha256=sha(sealed),
        manifest_sha256=sha(root / (name + "-manifest.json")),
    )
    save(root / (name + "-summary.json"), metadata)
    save("docs/semantic-perception/cycle-8-" + name + "-corpus.json", metadata)
    sealed.chmod(0)


def multiwoz(root, index):
    base = root / "new-sources/multiwoz"
    groups = defaultdict(list)
    for partition in ("train", "dev", "test"):
        for path in sorted((base / partition).glob("dialogues_*.json")):
            for row in source_rows(path):
                split = (
                    "train"
                    if partition == "train"
                    else (
                        "final"
                        if partition == "test"
                        else (
                            "calibration"
                            if int(digest(["cycle8-multiwoz", row["dialogue_id"]]), 16)
                            % 2
                            == 0
                            else "development"
                        )
                    )
                )
                groups[split].append(row)
    corpus, labels, manifest, excluded, counts = {}, {}, [], Counter(), {}
    seen = NearIndex()
    skipped_copy_annotations = Counter()
    for split, cap in (
        ("train", 512),
        ("calibration", 128),
        ("development", 128),
        ("final", 500),
    ):
        corpus[split] = []
        corrections = spans = deletions = 0
        for raw in sorted(
            groups[split],
            key=lambda d: digest(["cycle8-multiwoz-cap", d["dialogue_id"]]),
        ):
            if len(corpus[split]) >= cap:
                excluded[split + "_hash_cap"] += 1
                continue
            whole = "\n".join(t["utterance"] for t in raw["turns"])
            duplicate = index.match(whole) or seen.match(whole)
            if duplicate:
                excluded[split + "_whole_context_" + duplicate] += 1
                continue
            seen.add(whole)
            # Copy-from annotations have no observed source span; never fabricate offsets.
            for turn in raw["turns"]:
                for frame in turn["frames"]:
                    slots = frame.get("slots", [])
                    skipped_copy_annotations[split] += sum(
                        "start" not in s or "exclusive_end" not in s for s in slots
                    )
                    frame["slots"] = [
                        s for s in slots if "start" in s and "exclusive_end" in s
                    ]
            row, gold = pack_sgd(
                raw,
                "train" if split == "train" else "test" if split == "final" else "dev",
            )
            encoded = json.dumps(dict(row=row, gold=gold)).replace("sgd:", "multiwoz:")
            converted = json.loads(encoded)
            row, gold = converted["row"], converted["gold"]
            corrections += sum(len(v["corrections"]) for v in gold.values())
            spans += sum(len(v["slots"]) for v in gold.values())
            deletions += sum(len(v["deleted"]) for v in gold.values())
            if split == "final":
                labels.update(gold)
            else:
                row["labels"] = gold
            corpus[split].append(row)
            manifest.append(
                dict(
                    id=row["id"],
                    split=split,
                    context_hash=digest(normalized(whole)),
                    turn_ids=[t["id"] for t in row["turns"]],
                )
            )
        counts[split] = dict(
            dialogues=len(corpus[split]),
            user_turns=sum(
                t["speaker"] == "USER" for d in corpus[split] for t in d["turns"]
            ),
            correction_events=corrections,
            annotated_spans=spans,
            deleted_slots=deletions,
        )
    schemas = {
        s["service_name"]: s for s in json.loads((base / "schema.json").read_text())
    }
    save(root / "multiwoz-schemas.json", schemas)
    metadata = dict(
        source="https://github.com/budzianowski/multiwoz/tree/fe0c8e65cfcd8462bd33c86e35f21addc84ca82b/data/MultiWOZ_2.2",
        revision="fe0c8e65cfcd8462bd33c86e35f21addc84ca82b",
        license="MIT repository; underlying dataset attribution preserved in private source README",
        counts=counts,
        exclusions=dict(excluded),
        unlocated_copy_annotations=dict(skipped_copy_annotations),
        schemas_sha256=sha(root / "multiwoz-schemas.json"),
        population="Human task-oriented dialogue; task state changes, not lexical WSD or scope gold",
        independent_human_review=False,
        inference_inputs="Text and published schemas plus training vocabulary; no gold service IDs",
        duplicate_unit="Source dialogue IDs and whole-context normalized five-token Jaccard >= .8 including prior dialogue corpora",
    )
    write_corpus(root, "multiwoz", corpus, labels, manifest, metadata)
    return metadata


def redocred(root, index):
    groups = defaultdict(list)
    for part in ("train", "dev", "test"):
        for raw in source_rows(
            root / "new-sources/re-docred" / (part + "_revised.json")
        ):
            split = (
                "train"
                if part == "train"
                else (
                    "final"
                    if part == "test"
                    else (
                        "calibration"
                        if int(digest(["cycle8-rel", raw["title"]]), 16) % 2 == 0
                        else "development"
                    )
                )
            )
            groups[split].append(raw)
    corpus, labels, manifest, counts, excluded = {}, {}, [], {}, Counter()
    seen = NearIndex()
    titles = set()
    for split, cap in (
        ("train", 512),
        ("calibration", 64),
        ("development", 64),
        ("final", 256),
    ):
        corpus[split] = []
        mentions = relations = informative = 0
        for raw in sorted(
            groups[split], key=lambda r: digest(["cycle8-rel-cap", r["title"]])
        ):
            if len(corpus[split]) >= cap:
                excluded[split + "_hash_cap"] += 1
                continue
            text = ""
            token_offsets = []
            sentence_offsets = []
            for sent in raw["sents"]:
                if text:
                    text += "\n"
                begin = len(text)
                offsets = []
                for word in sent:
                    if offsets:
                        text += " "
                    start = len(text)
                    text += word
                    offsets.append((start, len(text)))
                token_offsets.append(offsets)
                sentence_offsets.append((begin, len(text)))
            source = normalized(raw["title"])
            duplicate = index.match(text) or seen.match(text)
            if source in titles or duplicate:
                excluded[split + "_" + (duplicate or "source")] += 1
                continue
            titles.add(source)
            seen.add(text)
            identifier = "redocred:" + digest(source)
            clusters = []
            for ci, cluster in enumerate(raw["vertexSet"]):
                values = []
                for m in cluster:
                    offsets = token_offsets[m["sent_id"]]
                    a, b = m["pos"]
                    start, end = offsets[a][0], offsets[b - 1][1]
                    values.append(
                        dict(
                            start=start, end=end, sentence=m["sent_id"], type=m["type"]
                        )
                    )
                clusters.append(
                    dict(id=identifier + ":entity:" + str(ci), mentions=values)
                )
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
            row = dict(
                id=identifier,
                source=source,
                text=text,
                sentence_offsets=sentence_offsets,
                split=split,
            )
            if split == "final":
                labels[identifier] = gold
            else:
                row["labels"] = gold
            corpus[split].append(row)
            manifest.append(
                dict(
                    id=identifier,
                    split=split,
                    context_hash=digest(normalized(text)),
                    source_hash=digest(source),
                )
            )
            mentions += sum(len(c["mentions"]) for c in clusters)
            relations += len(gold["relations"])
            informative += bool(gold["relations"])
        counts[split] = dict(
            documents=len(corpus[split]),
            mentions=mentions,
            relations=relations,
            annotated_informative_graphs=informative,
        )
    training = Counter(
        r["predicate"] for d in corpus["train"] for r in d["labels"]["relations"]
    )
    vocabulary = [
        k for k, _ in sorted(training.items(), key=lambda x: (-x[1], x[0]))[:8]
    ]
    save(
        root / "relation-vocabulary.json",
        dict(
            predicates=vocabulary,
            train_counts=dict(training),
            pair_cap=8,
            occurrence_cap=16,
            none_label="NONE",
            scope_defaults=dict(
                polarity="UNKNOWN",
                modality="UNKNOWN",
                attribution="UNKNOWN",
                temporal="UNKNOWN",
                correction_target="NONE",
            ),
            selection="Top eight training relation IDs only; fixed text-derived occurrence and source-order/proximity pair caps",
        ),
    )
    metadata = dict(
        source="https://github.com/tonytan48/Re-DocRED",
        revision="ccfb54f5ddf5836027c87badda10f6dfc56efaac",
        license="MIT repository; underlying Wikipedia/Wikidata text and provenance retained outside Git",
        counts=counts,
        exclusions=dict(excluded),
        vocabulary_hash=sha(root / "relation-vocabulary.json"),
        annotation_scope="Human revised entity coreference, relations and evidence sentence annotations; no independently annotated lexical sense, polarity, modality, attribution, temporal scope or unresolved ambiguity",
        independent_human_review=False,
        scope_gates="UNAVAILABLE_ANNOTATION",
        automatic_input="Source text and sentence offsets only; gold mention clusters are sealed in final and reserved for oracle/evaluation",
    )
    write_corpus(root, "redocred", corpus, labels, manifest, metadata)
    return metadata


if __name__ == "__main__":
    root = Path(".semantic/cycle-8")
    index = prior_index(root)
    print(
        json.dumps(
            dict(multiwoz=multiwoz(root, index), redocred=redocred(root, index))
        ),
        flush=True,
    )
