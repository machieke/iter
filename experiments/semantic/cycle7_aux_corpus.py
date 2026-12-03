"""Text-private WiC-TSV and whole-dialogue SGD packaging with sealed labels."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from perception.contracts import digest

from .cycle4_corpus import save
from .cycle7_corpus import NearIndex, normalized, previous_contexts, sha


def previous(root):
    index = NearIndex()
    for text in previous_contexts():
        index.add(text)
    for line in (root / "rows.jsonl").open():
        index.add(json.loads(line)["text"])
    for p in json.loads((root / "inventory.json").read_text()):
        index.add(p["definition"])
    return index


def wic(root, index):
    base = next((root / "sources").glob("wic-tsv-*/data/en"))
    data = defaultdict(list)
    rejected = Counter()
    labels = {}
    holdout_expressions = set()
    seen_inputs = set()
    context_splits = {}
    # Holdout membership is fixed by the publisher, never by its binary labels.
    for folder, prefix in [("Development", "dev"), ("Training", "train")]:
        examples = (base / folder / (prefix + "_examples.txt")).read_text().splitlines()
        definitions = (
            (base / folder / (prefix + "_definitions.txt")).read_text().splitlines()
        )
        gold = (base / folder / (prefix + "_labels.txt")).read_text().splitlines()
        assert len(examples) == len(definitions) == len(gold)
        for i, (line, definition, label) in enumerate(zip(examples, definitions, gold)):
            word, target, text = line.split("\t", 2)
            expression = word.casefold()
            if folder == "Development":
                holdout_expressions.add(expression)
            elif expression in holdout_expressions:
                rejected["training_expression_overlap"] += 1
                continue
            tokens = list(re.finditer(r"\S+", text))
            token = int(target)
            # Publisher examples specify a token position, not a lemma offset.
            if token < 0 or token >= len(tokens):
                raise ValueError("Invalid WiC-TSV target index")
            start = tokens[token].start()
            end = tokens[token].end()
            # Multiword target labels may span adjacent whitespace tokens.
            count = len(word.split())
            if count > 1 and token + count <= len(tokens):
                end = tokens[token + count - 1].end()
            duplicate = index.match(text)
            if duplicate:
                rejected["context_" + duplicate] += 1
                continue
            split = (
                "final"
                if folder == "Development"
                else (
                    "calibration"
                    if int(digest("wic-tsv:" + expression)[:8], 16) % 4 == 0
                    else "train"
                )
            )
            context_key = digest(normalized(text))
            if context_key in context_splits and context_splits[context_key] != split:
                rejected["cross_split_context"] += 1
                continue
            context_splits[context_key] = split
            input_key = digest([context_key, start, end, definition])
            if input_key in seen_inputs:
                rejected["identical_candidate_input"] += 1
                continue
            seen_inputs.add(input_key)
            identifier = f"wic-tsv:{prefix}:{i}"
            row = dict(
                id=identifier,
                text=text,
                expression=expression,
                document="wic-tsv:context:" + context_key,
                start=start,
                end=end,
                surface=text[start:end],
                definition=definition,
                split=split,
                publisher_index=i,
            )
            if label not in {"T", "F"}:
                raise ValueError("Unknown WiC-TSV label")
            if split == "final":
                labels[identifier] = label == "T"
            else:
                row["label"] = label == "T"
            data[split].append(row)
    for split in data.values():
        for row in split:
            index.add(row["text"])
    save(root / "wic-corpus.json", dict(data))
    save(root / "wic-sealed-labels.json", labels)
    summary = dict(
        source_revision="7bddf326add99eb40a2b85a331deffafead2a73f",
        counts={s: len(v) for s, v in data.items()},
        excluded=dict(rejected),
        license="English data CC BY 4.0; repository code MIT",
        source="https://github.com/semantic-web-company/wic-tsv",
        official_test="BLOCKED: no released labels in pinned tree",
        within_context="Distinct definition alternatives retained as a single clustered context group",
        repair="Attempt 1 incorrectly deduplicated distinct definition alternatives; repaired before any scoring, original hashes retained",
        role="Official development is a separately named auxiliary holdout; no template selection",
        corpus_sha256=sha(root / "wic-corpus.json"),
        sealed_sha256=sha(root / "wic-sealed-labels.json"),
    )
    save(root / "wic-summary.json", summary)
    save("docs/semantic-perception/cycle-7-wic-corpus.json", summary)
    (root / "wic-sealed-labels.json").chmod(0)
    return summary


def pack_dialogue(raw, source_partition):
    identifier = "sgd:" + source_partition + ":" + raw["dialogue_id"]
    turns, labels, state = [], {}, {}
    for i, turn in enumerate(raw["turns"]):
        tid = identifier + ":" + str(i)
        text = turn["utterance"]
        turns.append(dict(id=tid, text=text, speaker=turn["speaker"], turn=i))
        if turn["speaker"] != "USER":
            continue
        current = dict(state)
        slots, deleted, actions = [], [], []
        for frame in turn["frames"]:
            service = frame["service"]
            prefix = service + "."
            values = frame.get("state", {}).get("slot_values", {})
            frame_state = {prefix + k: sorted(set(v)) for k, v in values.items() if v}
            for key in list(current):
                if key.startswith(prefix) and key not in frame_state:
                    del current[key]
                    deleted.append(key)
            current.update(frame_state)
            for slot in frame.get("slots", []):
                start, end = slot["start"], slot["exclusive_end"]
                assert 0 <= start < end <= len(text)
                slots.append(
                    dict(
                        slot=prefix + slot["slot"],
                        start=start,
                        end=end,
                        surface=text[start:end],
                        values=values.get(slot["slot"], []),
                    )
                )
            actions.extend(dict(a, service=service) for a in frame.get("actions", []))
        changes = {
            key: dict(before=state[key], after=value)
            for key, value in current.items()
            if state.get(key) and state[key] != value
        }
        labels[tid] = dict(
            state=current,
            slots=slots,
            corrections=changes,
            deleted=deleted,
            actions=actions,
            explicit_correction_cue=bool(
                re.search(
                    r"\b(?:actually|instead|rather|sorry|change|correction)\b",
                    text,
                    re.I,
                )
            ),
        )
        state = current
    return dict(id=identifier, turns=turns), labels


def sgd(root, index):
    base = next((root / "sources").glob("dstc8-schema-guided-dialogue-*"))
    groups, schemas = defaultdict(list), {}
    previous_final = {
        d["id"]
        for d in json.loads(Path(".semantic/cycle-6/sgd-corpus.json").read_text())[
            "final"
        ]
    }
    for source_split in ("train", "dev", "test"):
        for schema in json.loads((base / source_split / "schema.json").read_text()):
            key = schema["service_name"]
            if key in schemas and schemas[key] != schema:
                raise ValueError("Conflicting public service schema")
            schemas[key] = schema
        for path in sorted((base / source_split).glob("dialogues_*.json")):
            for raw in json.loads(path.read_text()):
                if (
                    source_split == "test"
                    and ("sgd:test:" + raw["dialogue_id"]) in previous_final
                ):
                    continue
                split = (
                    "train"
                    if source_split == "train"
                    else (
                        "final"
                        if source_split == "test"
                        else (
                            "calibration"
                            if int(digest("sgd:" + raw["dialogue_id"])[:8], 16) % 2 == 0
                            else "development"
                        )
                    )
                )
                groups[split].append(raw)
    corpus, labels, manifest, excluded, counts = {}, {}, [], Counter(), {}
    seen = NearIndex()
    for split in ("train", "calibration", "development", "final"):
        corpus[split] = []
        cap = (
            1000
            if split == "train"
            else 2000 if split == "final" else len(groups[split])
        )
        corrections = deletions = span_count = explicit = 0
        for raw in sorted(
            groups[split], key=lambda d: digest("cycle7-sgd:" + d["dialogue_id"])
        ):
            whole = "\n".join(t["utterance"] for t in raw["turns"])
            duplicate = index.match(whole) or seen.match(whole)
            if duplicate:
                excluded[split + "_whole_dialogue_" + duplicate] += 1
                continue
            seen.add(whole)
            if len(corpus[split]) >= cap:
                excluded[split + "_hash_cap"] += 1
                continue
            row, gold = pack_dialogue(
                raw,
                "train" if split == "train" else "test" if split == "final" else "dev",
            )
            corrections += sum(len(v["corrections"]) for v in gold.values())
            deletions += sum(len(v["deleted"]) for v in gold.values())
            span_count += sum(len(v["slots"]) for v in gold.values())
            explicit += sum(
                len(v["corrections"])
                for v in gold.values()
                if v["explicit_correction_cue"]
            )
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
            deleted_slots=deletions,
            annotated_spans=span_count,
            corrections_with_explicit_cue=explicit,
        )
    final_ids = {
        t["id"] for d in corpus["final"] for t in d["turns"] if t["speaker"] == "USER"
    }
    assert set(labels) == final_ids
    assert len({d["id"] for s in corpus.values() for d in s}) == sum(
        map(len, corpus.values())
    )
    save(root / "sgd-corpus.json", corpus)
    save(root / "sgd-schemas.json", schemas)
    save(root / "sgd-sealed-labels.json", labels)
    save(root / "sgd-manifest.json", manifest)
    summary = dict(
        source_revision="e852981ae34990f4358979625854259302feaa78",
        license="CC BY-SA 4.0",
        source="https://github.com/google-research-datasets/dstc8-schema-guided-dialogue",
        counts=counts,
        exclusions=dict(excluded),
        corpus_sha256=sha(root / "sgd-corpus.json"),
        schemas_sha256=sha(root / "sgd-schemas.json"),
        labels_sha256=sha(root / "sgd-sealed-labels.json"),
        manifest_sha256=sha(root / "sgd-manifest.json"),
        population="Crowd-worker paraphrases of simulated tasks",
        state="Carry inactive services; update each annotated active service, including within-service deletions",
        duplicate_unit="Whole dialogue exact and five-token-shingle Jaccard >=.8; shared greetings are not independent documents",
        inference_inputs="Text plus all published schemas and training vocabulary; no gold service IDs",
        independent_human_review=False,
    )
    save(root / "sgd-summary.json", summary)
    save("docs/semantic-perception/cycle-7-sgd-corpus.json", summary)
    (root / "sgd-sealed-labels.json").chmod(0)
    return summary


if __name__ == "__main__":
    sgd(Path(".semantic/cycle-7"), previous(Path(".semantic/cycle-7")))
