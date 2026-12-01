"""Reproducible, text-local SemCor/WordNet splits for Cycle 3.

Run with --download to acquire the two public archives. Only the text-free
manifest belongs in Git; local rows and definitions retain the source notices.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from perception.contracts import UNKNOWN, digest

SOURCES = {
    "semcor": "126fa2e829ab63edd5b3fd9de45ef1d60d6880e01e25abc55b5ac7918a824655",
    "wordnet": "cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59",
}


def bucket(value, modulus):
    return int(hashlib.sha256(value.encode()).hexdigest(), 16) % modulus


def reserved(expression, concept):
    return bucket(expression, 40) == 0 or bucket(concept, 50) == 0


def base_split(document, domain):
    if domain == "j":
        return "evaluation"
    return {7: "development", 8: "calibration", 9: "evaluation"}.get(
        bucket(document, 10), "train"
    )


def normalized(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def shingles(text):
    tokens = normalized(text).split()
    return {tuple(tokens[i : i + 5]) for i in range(len(tokens) - 4)} or {tuple(tokens)}


def deduplicate(contexts):
    """Deterministic exact and exhaustive shared-shingle near-duplicate removal.

    Training has no priority: canonical document/sentence order chooses one
    representative. Exclude all later exact copies and cross-partition near
    copies. No probabilistic minhash false negatives at the declared threshold.
    """
    exact, index, accepted, sets, dropped = {}, defaultdict(list), [], [], Counter()
    for row in sorted(contexts, key=lambda x: x["context_id"]):
        key = normalized(row["text"])
        if key in exact:
            dropped["exact"] += 1
            continue
        current = shingles(row["text"])
        candidates = set(i for s in current for i in index[s])
        near = False
        for i in candidates:
            if accepted[i]["split"] == row["split"]:
                continue
            other = sets[i]
            if min(len(current), len(other)) / max(len(current), len(other)) < 0.8:
                continue
            if len(current & other) / len(current | other) >= 0.8:
                near = True
                break
        if near:
            dropped["cross_split_near"] += 1
            continue
        exact[key] = row["context_id"]
        for s in current:
            index[s].append(len(accepted))
        accepted.append(row)
        sets.append(current)
    return accepted, dict(dropped)


def balanced(rows, limit):
    groups = defaultdict(list)
    for row in rows:
        groups[row["expression"]].append(row)
    for group in groups.values():
        group.sort(key=lambda r: digest(r["id"]))
    result = []
    for depth in range(max(map(len, groups.values()), default=0)):
        for name in sorted(groups, key=lambda x: digest(x)):
            if depth < len(groups[name]):
                result.append(groups[name][depth])
                if len(result) == limit:
                    return result
    return result


def nested_order(rows, seed):
    """Shuffle complete documents, then mentions; all requested sizes are prefixes."""
    return sorted(
        range(len(rows)),
        key=lambda i: (
            digest([seed, rows[i]["document"]]),
            digest([seed, rows[i]["id"]]),
        ),
    )


def validate_manifest(rows):
    seen_ids, documents, contexts = set(), {}, {}
    for row in rows:
        if row["id"] in seen_ids:
            raise ValueError("Duplicate observation ID")
        seen_ids.add(row["id"])
        for key, mapping in (
            (row["document"], documents),
            (row["context_hash"], contexts),
        ):
            if key in mapping and mapping[key] != row["split"]:
                raise ValueError("Document/context leakage")
            mapping[key] = row["split"]
        if row["split"] != "evaluation" and reserved(row["expression"], row["concept"]):
            raise ValueError("Held-out expression/concept leakage")
    return True


def build(root, download=False):
    import nltk
    from nltk.corpus import wordnet as wn

    root = Path(root)
    source = root / "sources"
    source.mkdir(parents=True, exist_ok=True)
    corpus_dir = source / "corpora"
    corpus_dir.mkdir(exist_ok=True)
    for name, expected in SOURCES.items():
        path = source / (name + ".zip")
        if not path.exists() and download:
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "2",
                    "--max-time",
                    "180",
                    f"https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/{name}.zip",
                    "-o",
                    str(path),
                ],
                check=True,
            )
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Source archive hash mismatch: " + name)
        link = corpus_dir / (name + ".zip")
        if not link.exists():
            link.symlink_to(path.resolve())
        with zipfile.ZipFile(path) as archive:
            for notice in ("LICENSE", "README"):
                target = source / (name + "-" + notice)
                if name + "/" + notice in archive.namelist():
                    target.write_bytes(archive.read(name + "/" + notice))
    nltk.data.path.insert(0, str(source.resolve()))
    wn.ensure_loaded()
    contexts, skipped = [], Counter()
    with zipfile.ZipFile(source / "semcor.zip") as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith(".xml"):
                continue
            document = Path(name).stem
            domain = document[3] if document.startswith("br-") else "other"
            tree = ET.fromstring(archive.read(name))
            for sentence in tree.iter("s"):
                parts, mentions, offset = [], [], 0
                for token in sentence:
                    text = "".join(token.itertext()).replace("_", " ")
                    if not text:
                        continue
                    start = offset
                    parts.append(text)
                    offset += len(text) + 1
                    lemma, lexsn = token.get("lemma"), token.get("lexsn")
                    if not lemma or not lexsn or token.get("wnsn") == "0":
                        skipped["unannotated_or_unmapped_token"] += 1
                        continue
                    if ";" in lexsn or ";" in lemma:
                        skipped["multiple_sense_annotation"] += 1
                        continue
                    try:
                        sense = wn.lemma_from_key(lemma + "%" + lexsn).synset().name()
                    except (
                        ValueError,
                        KeyError,
                        nltk.corpus.reader.wordnet.WordNetError,
                    ):
                        skipped["wordnet_mapping_failure"] += 1
                        continue
                    mentions.append(
                        {
                            "start": start,
                            "end": offset - 1,
                            "expression": lemma.replace("_", " ").casefold(),
                            "concept": sense,
                            "pos": token.get("pos", ""),
                        }
                    )
                text = " ".join(parts)
                if not mentions or len(text.split()) > 100:
                    skipped["empty_or_overlong_context"] += 1
                    continue
                split = base_split(document, domain)
                if split != "evaluation" and any(
                    reserved(m["expression"], m["concept"]) for m in mentions
                ):
                    skipped["reserved_context"] += 1
                    continue
                contexts.append(
                    {
                        "context_id": document + ":" + sentence.get("snum"),
                        "document": document,
                        "domain": domain,
                        "split": split,
                        "text": text,
                        "mentions": mentions,
                    }
                )
    contexts, duplicates = deduplicate(contexts)
    observations = []
    for context in contexts:
        for i, mention in enumerate(context["mentions"]):
            observations.append(
                {k: v for k, v in context.items() if k != "mentions"}
                | mention
                | {
                    "id": context["context_id"] + ":" + str(i),
                    "context_hash": digest(normalized(context["text"])),
                }
            )
    counts = defaultdict(Counter)
    for row in observations:
        if row["split"] == "evaluation":
            counts[row["expression"]][row["concept"]] += 1
    eligible = [
        e for e, senses in counts.items() if sum(n >= 2 for n in senses.values()) >= 2
    ]
    chosen = sorted(eligible, key=lambda e: (-sum(counts[e].values()), digest(e)))[:160]
    expression_set = set(chosen)
    train = [r for r in observations if r["split"] == "train"]
    # Keep the union needed by every 50k seed, never silently reuse the same prefix.
    selected_train = set(
        i for seed in range(3) for i in nested_order(train, seed)[:50000]
    )
    train = [r for i, r in enumerate(train) if i in selected_train]
    rows = train[:]
    for split in ("development", "calibration", "evaluation"):
        rows += balanced(
            [
                r
                for r in observations
                if r["split"] == split and r["expression"] in expression_set
            ],
            2400,
        )
    # WordNet inventory is independent of observed query sense labels. Aliases
    # and definitions for held-out concepts are never passed to alignment fitting.
    inventory = {}
    for expression in sorted(expression_set):
        if bucket(expression, 37) == 0:
            continue
        for synset in wn.synsets(expression.replace(" ", "_")):
            if bucket(synset.name(), 7) == 0:
                continue
            aliases = [x.replace("_", " ").casefold() for x in synset.lemma_names()]
            if synset.name() not in inventory:
                head = expression
                text = head + ": " + synset.definition()
                inventory[synset.name()] = {
                    "id": synset.name(),
                    "text": text,
                    "start": 0,
                    "end": len(head),
                    "aliases": aliases,
                    "definition_source": "WordNet-3.0",
                    "expression": head,
                }
    inventory = [inventory[k] for k in sorted(inventory)]
    known = {x["id"] for x in inventory}
    for row in rows:
        row["target"] = (
            row["concept"]
            if row["concept"] in known and bucket(row["expression"], 37) != 0
            else UNKNOWN
        )
        row["tracks"] = ["document"]
        if row["domain"] == "j":
            row["tracks"].append("heldout_domain")
        if bucket(row["expression"], 40) == 0:
            row["tracks"].append("heldout_expression")
        if bucket(row["concept"], 50) == 0:
            row["tracks"].append("heldout_concept")
        row["candidate_ids"] = [
            x["id"] for x in inventory if row["expression"] in x["aliases"]
        ]
    validate_manifest(rows)
    root.mkdir(exist_ok=True)
    (root / "rows.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    )
    (root / "inventory.json").write_text(json.dumps(inventory, sort_keys=True) + "\n")
    public = [
        {k: v for k, v in r.items() if k not in {"text", "candidate_ids"}} for r in rows
    ]
    summary = {
        "sources": SOURCES,
        "rows_hash": digest(rows),
        "inventory_hash": digest(inventory),
        "excluded": dict(skipped),
        "duplicates": duplicates,
        "eligible_ambiguous_expressions": len(eligible),
        "selected_expressions": chosen,
        "source_contexts": len(contexts),
        "partitions": {},
    }
    for split in ("train", "development", "calibration", "evaluation"):
        subset = [r for r in rows if r["split"] == split]
        summary["partitions"][split] = {
            "mentions": len(subset),
            "contexts": len({r["context_id"] for r in subset}),
            "documents": len({r["document"] for r in subset}),
            "expressions": len({r["expression"] for r in subset}),
            "concepts": len({r["concept"] for r in subset}),
            "unknown": sum(r["target"] == UNKNOWN for r in subset),
            "tracks": dict(Counter(t for r in subset for t in r["tracks"])),
        }
    summary["manifest_hash"] = digest(public)
    (root / "manifest.json").write_text(
        json.dumps({"summary": summary, "observations": public}, sort_keys=True) + "\n"
    )
    (root / "corpus-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return rows, inventory, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".semantic/cycle-3")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    build(args.root, args.download)
