"""Pinned local research corpora; final labels live in a separate sealed file."""

import argparse
import gzip
import hashlib
import json
import re
import shutil
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from perception.contracts import UNKNOWN, digest

from .cycle3_corpus import SOURCES, balanced, bucket, nested_order, normalized, shingles

WIC_SHA = "f1a2fb67d903c5b9b1180f1035d4228f7c0254e8f5f868d556235457046bd4b2"
WSD_SHA = "94cdba10b04cc420d36dcf747e0562be8b5e3173c2d5d6febe6441d0ca2e5f62"


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def withheld(expression, sense):
    return bucket(expression, 37) == 0 or bucket(sense, 7) == 0


def wsd_identifier(source, identifier):
    """The unified WSD archives reuse document/sentence/token IDs per source."""
    return f"{source}:{identifier}"


def validate_observations(rows):
    seen, contexts = set(), {}
    for row in rows:
        if row["id"] in seen:
            raise ValueError("Duplicate observation ID; namespace IDs by corpus source")
        seen.add(row["id"])
        if "context_id" in row:
            identity = (row.get("document"), row.get("text"))
            previous = contexts.setdefault(row["context_id"], identity)
            if previous != identity:
                raise ValueError(
                    "Context ID refers to different source documents or text"
                )


def spans(sentence, lookup):
    parts, mentions, offset = [], [], 0
    for token in sentence:
        text = "".join(token.itertext()).replace("_", " ")
        if not text:
            continue
        start = offset
        parts.append(text)
        offset += len(text) + 1
        result = lookup(token)
        if result:
            expression, senses, identifier = result
            mentions.append(
                dict(
                    start=start,
                    end=offset - 1,
                    expression=expression.replace("_", " ").casefold(),
                    senses=senses,
                    id=identifier,
                    pos=token.get("pos", ""),
                )
            )
    return " ".join(parts), mentions


def build(root, old_root):
    import nltk
    from nltk.corpus import wordnet as wn

    root, old_root = Path(root), Path(old_root)
    source = root / "sources"
    source.mkdir(parents=True, exist_ok=True)
    (source / "corpora").mkdir(exist_ok=True)
    for name, expected in SOURCES.items():
        path = source / (name + ".zip")
        if not path.exists():
            shutil.copyfile(old_root / "sources" / path.name, path)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
        link = source / "corpora" / path.name
        if not link.exists():
            link.symlink_to(path.resolve())
    for name, expected in [("wic", WIC_SHA), ("wsd.zip", WSD_SHA)]:
        assert hashlib.sha256((source / name).read_bytes()).hexdigest() == expected
    nltk.data.path.insert(0, str(source.resolve()))
    wn.ensure_loaded()
    skipped = Counter()

    def semcor_lookup(token):
        lemma, lexsn = token.get("lemma"), token.get("lexsn")
        if not lemma or not lexsn or token.get("wnsn") == "0" or ";" in lemma + lexsn:
            return None
        try:
            sense = wn.lemma_from_key(lemma + "%" + lexsn).synset().name()
        except (ValueError, KeyError, nltk.corpus.reader.wordnet.WordNetError):
            skipped["unmapped_semcor"] += 1
            return None
        return lemma, [sense], None

    contexts = []
    with zipfile.ZipFile(source / "semcor.zip") as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith(".xml"):
                continue
            document = "semcor:" + Path(name).stem
            split = {8: "development", 9: "calibration"}.get(
                bucket("cycle4:" + document, 10), "train"
            )
            for sentence in ET.fromstring(archive.read(name)).iter("s"):
                text, mentions = spans(sentence, semcor_lookup)
                if not mentions or len(text.split()) > 100:
                    skipped["semcor_empty_or_long"] += 1
                    continue
                context_id = document + ":" + sentence.get("snum")
                contexts.append(
                    dict(
                        context_id=context_id,
                        document=document,
                        source="SemCor/Brown",
                        split=split,
                        text=text,
                        mentions=mentions,
                    )
                )

    # Exact and near duplicates are removed before any label-based balancing.
    accepted, inverted, known_shingles, exact = [], defaultdict(set), [], set()

    def accept_context(context, previous=True):
        key = normalized(context["text"])
        ss = shingles(key)
        if key in exact:
            skipped["exact_duplicate"] += 1
            return False
        candidates = set().union(*(inverted[s] for s in ss))
        for i in candidates:
            if len(ss & known_shingles[i]) / len(ss | known_shingles[i]) >= 0.8:
                skipped["near_duplicate"] += 1
                return False
        exact.add(key)
        i = len(known_shingles)
        known_shingles.append(ss)
        for s in ss:
            inverted[s].add(i)
        return True

    priority = {"train": 0, "development": 1, "calibration": 2}
    for context in sorted(
        contexts, key=lambda x: (priority[x["split"]], x["context_id"])
    ):
        if accept_context(context):
            accepted.append(context)
    observations = []
    for context in accepted:
        for i, mention in enumerate(context["mentions"]):
            sense = mention["senses"][0]
            if context["split"] == "train" and withheld(mention["expression"], sense):
                skipped["withheld_training_target"] += 1
                continue
            observations.append(
                {k: v for k, v in context.items() if k != "mentions"}
                | mention
                | dict(
                    id=context["context_id"] + ":" + str(i),
                    concept=sense,
                    context_hash=digest(normalized(context["text"])),
                )
            )
    train = [r for r in observations if r["split"] == "train"]
    counts = Counter(r["expression"] for r in train)
    ambiguous = [e for e in counts if len(wn.synsets(e.replace(" ", "_"))) > 1]
    chosen = sorted(ambiguous, key=lambda e: (-counts[e], digest(e)))[:800]
    chosen += sorted(
        (e for e in counts if " " in e and e not in chosen),
        key=lambda e: (-counts[e], digest(e)),
    )[:200]
    inventory = {}
    for expression in chosen:
        if bucket(expression, 37) == 0:
            continue
        for synset in wn.synsets(expression.replace(" ", "_")):
            if bucket(synset.name(), 7) == 0:
                continue
            head = synset.lemma_names()[0].replace("_", " ")
            inventory.setdefault(
                synset.name(),
                dict(
                    id=synset.name(),
                    expression=head.casefold(),
                    text=head + ": " + synset.definition(),
                    start=0,
                    end=len(head),
                    aliases=[
                        x.replace("_", " ").casefold() for x in synset.lemma_names()
                    ],
                    definition_source="WordNet-3.0",
                ),
            )
    inventory = [inventory[k] for k in sorted(inventory)]
    known = {x["id"] for x in inventory}
    if len(train) < 50000:
        raise ValueError("Training target not reached: " + str(len(train)))
    keep = {i for seed in range(3) for i in nested_order(train, seed)[:50000]}
    rows = [r for i, r in enumerate(train) if i in keep]
    for split in ("development", "calibration"):
        rows += balanced(
            [
                r
                for r in observations
                if r["split"] == split and r["expression"] in chosen
            ],
            2400,
        )
    for row in rows:
        row["target"] = (
            row["concept"]
            if row["concept"] in known and bucket(row["expression"], 37)
            else UNKNOWN
        )

    # Older inspected contexts can never become new final examples.
    for line in (old_root / "rows.jsonl").open():
        old = json.loads(line)
        if old["split"] != "train":
            accept_context(old)
    for prototype in inventory:
        accept_context(prototype)
    sealed, coverage = {}, Counter()
    with zipfile.ZipFile(source / "wsd.zip") as archive:
        prefix = "WSD_Unified_Evaluation_Datasets/"
        (source / "wsd-README").write_bytes(archive.read(prefix + "README"))
        for dataset in ("semeval2013", "semeval2015", "senseval2", "senseval3"):
            base = prefix + dataset + "/" + dataset
            gold = {
                s[0]: s[1:]
                for line in archive.read(base + ".gold.key.txt").decode().splitlines()
                if (s := line.split())
            }

            def lookup(token):
                if token.tag != "instance":
                    return None
                senses = sorted(
                    {
                        wn.lemma_from_key(key).synset().name()
                        for key in gold[token.get("id")]
                    }
                )
                return (
                    token.get("lemma"),
                    senses,
                    wsd_identifier(dataset, token.get("id")),
                )

            tree = ET.fromstring(archive.read(base + ".data.xml"))
            for document in tree.findall("text"):
                for sentence in document.findall("sentence"):
                    text, mentions = spans(sentence, lookup)
                    context = dict(
                        context_id=wsd_identifier(dataset, sentence.get("id")),
                        document=dataset + ":" + document.get("id"),
                        source=dataset,
                        split="evaluation",
                        text=text,
                        track="source_disjoint"
                        if dataset.startswith("semeval")
                        else "supplementary",
                    )
                    if len(text.split()) > 100 or not accept_context(context):
                        skipped["final_context_excluded"] += len(mentions)
                        continue
                    for mention in mentions:
                        targets = [
                            s
                            for s in mention["senses"]
                            if s in known and bucket(mention["expression"], 37)
                        ]
                        target = targets[0] if targets else UNKNOWN
                        sealed[mention["id"]] = dict(
                            target=target,
                            targets=targets or [UNKNOWN],
                            concept=mention["senses"][0],
                            senses=mention["senses"],
                        )
                        row = (
                            context
                            | {k: v for k, v in mention.items() if k != "senses"}
                            | dict(context_hash=digest(normalized(text)))
                        )
                        rows.append(row)
                        coverage[dataset] += 1
                        coverage["unknown"] += target == UNKNOWN
                        coverage["multiword"] += " " in mention["expression"]

    # WiC remains a separate binary task; pair labels are also sealed.
    wic_rows, wic_labels, wic_seen = [], {}, set()
    with zipfile.ZipFile(source / "wic") as archive:
        (source / "wic-README.txt").write_bytes(archive.read("README.txt"))
        development_expressions = set()
        for split in ("train", "dev", "test"):
            lines = archive.read(f"{split}/{split}.data.txt").decode().splitlines()
            labels = archive.read(f"{split}/{split}.gold.txt").decode().splitlines()
            for i, (line, label) in enumerate(zip(lines, labels)):
                expression, pos, positions, left, right = line.split("\t")
                keys = [normalized(left), normalized(right)]
                # All test expressions that occurred in WiC development are excluded.
                if split == "test" and expression in development_expressions:
                    skipped["wic_expression_overlap"] += 1
                    continue
                if any(k in exact or k in wic_seen for k in keys):
                    skipped["wic_context_overlap"] += 1
                    continue
                if split != "test":
                    development_expressions.add(expression)
                wic_seen.update(keys)
                pair_id = f"wic:{split}:{i}"
                for side, (text, index) in enumerate(
                    zip((left, right), map(int, positions.split("-")))
                ):
                    tokens = list(re.finditer(r"\S+", text))
                    token = tokens[index]
                    wic_rows.append(
                        dict(
                            id=pair_id + f":{side}",
                            pair_id=pair_id,
                            side=side,
                            text=text,
                            expression=expression,
                            pos=pos,
                            start=token.start(),
                            end=token.end(),
                            split="evaluation"
                            if split == "test"
                            else "calibration"
                            if split == "dev"
                            else "development",
                        )
                    )
                wic_labels[pair_id] = label == "T"
    validate_observations(rows)
    if set(sealed) != {r["id"] for r in rows if r["split"] == "evaluation"}:
        raise ValueError("Final labels do not cover the unique evaluation observations")
    save(root / "inventory.json", inventory)
    (root / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    save(root / "sealed-final-labels.json", sealed)
    save(root / "wic-rows.json", wic_rows)
    save(root / "sealed-wic-labels.json", wic_labels)
    save(
        root / "wic-selection-labels.json",
        {
            key: value
            for key, value in wic_labels.items()
            if not key.startswith("wic:test:")
        },
    )
    manifests = [{k: v for k, v in r.items() if k != "text"} for r in rows]
    summary = dict(
        source_hashes={**SOURCES, "wic": WIC_SHA, "wsd": WSD_SHA},
        inventory_hash=digest(inventory),
        rows_hash=digest(rows),
        manifest_hash=digest(manifests),
        sealed_label_hash=digest(sealed),
        inventory_size=len(inventory),
        selected_training_expressions=len(chosen),
        exclusions=dict(skipped),
        final_coverage=dict(coverage),
        partitions={},
    )
    for split in ("train", "development", "calibration", "evaluation"):
        subset = [r for r in rows if r["split"] == split]
        summary["partitions"][split] = dict(
            mentions=len(subset),
            contexts=len({r["context_id"] for r in subset}),
            documents=len({r["document"] for r in subset}),
            expressions=len({r["expression"] for r in subset}),
        )
    summary["wic"] = dict(Counter(r["split"] for r in wic_rows))
    summary["final_labels_opened_by_selection"] = False
    save(root / "corpus-summary.json", summary)
    (root / "manifest.json.gz").write_bytes(
        gzip.compress(json.dumps(manifests, sort_keys=True).encode(), mtime=0)
    )
    print(json.dumps(summary, indent=2))


def load(root, final=False):
    root = Path(root)
    rows = [json.loads(line) for line in (root / "rows.jsonl").open()]
    validate_observations(rows)
    if final:
        if not (root / "selection-lock.json").exists():
            raise ValueError("Selection must be locked before final labels are opened")
        labels = json.loads((root / "sealed-final-labels.json").read_text())
        if set(labels) != {r["id"] for r in rows if r["split"] == "evaluation"}:
            raise ValueError("Final label IDs differ from evaluation observation IDs")
        rows = [row | labels.get(row["id"], {}) for row in rows]
    return rows, json.loads((root / "inventory.json").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".semantic/cycle-4")
    parser.add_argument("--old-root", default=".semantic/cycle-3")
    args = parser.parse_args()
    build(args.root, args.old_root)
