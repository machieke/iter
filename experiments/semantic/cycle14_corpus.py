"""Audited, source-disjoint component cohorts; final labels remain sealed."""

import argparse
import hashlib
import json
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from perception.contracts import digest
from .cycle4_corpus import save
from .cycle8_aux_corpus import source_rows
from .cycle8_corpus import NearIndex, normalized, previous_contexts, sha
from .cycle10_corpus import pack, SOURCE_HASHES

ROOT = Path(".semantic/cycle-14")
UP_REV = "b955f2aa8295834fcd0256c131de641116a8443a"
UP_BLOBS = {
    "train": "dd8eb16b1bda3787d600735f3b3ad50c4203865c",
    "dev": "6a6de224be4d31ac587808f7db61ac1a616825f7",
    "test": "d4b0beea7500a4a6e9a008747bc68104bdcfc22b",
}
CAPS = {"train": 0, "calibration": 0, "development": 0, "final": 96}
ROLE_CAPS = {"train": 0, "calibration": 0, "development": 0, "final": 96}


def previous():
    near, sources = NearIndex(), set()
    for text in previous_contexts():
        near.add(text)
    paths = [".semantic/cycle-8/redocred-corpus.json"] + [
        f".semantic/cycle-{n}/component-corpus.json" for n in (9, 10, 11, 12, 13)
    ]
    for path in paths:
        for rows in json.loads(Path(path).read_text()).values():
            for row in rows:
                sources.add(row["source"])
                near.add(row["text"])
    for n in (11, 12, 13):
        role_path = Path(f".semantic/cycle-{n}/role-corpus.json")
        for rows in json.loads(role_path.read_text()).values():
            for row in rows:
                near.add(row["text"])
        paths.append(str(role_path))
    for line in Path(".semantic/cycle-8/rows.jsonl").open():
        near.add(json.loads(line)["text"])
    return near, sources, {p: sha(p) for p in paths}


def clean_labels(gold):
    by_span = defaultdict(set)
    duplicates = 0
    for ci, cluster in enumerate(gold["clusters"]):
        unique = {}
        for m in cluster["mentions"]:
            key = (m["start"], m["end"])
            by_span[key].add(ci)
            duplicates += key in unique
            unique[key] = m
        cluster["mentions"] = [unique[k] for k in sorted(unique)]
    return duplicates, any(len(v) > 1 for v in by_span.values())


def build_components(root):
    near, sources, previous_hashes = previous()
    seen = NearIndex()
    excluded = Counter()
    groups = defaultdict(list)
    for part in ("train", "dev", "test"):
        path = Path(".semantic/cycle-8/new-sources/re-docred") / (
            part + "_revised.json"
        )
        raw = source_rows(path)
        path.chmod(0o600)
        try:
            assert sha(path) == SOURCE_HASHES[part]
        finally:
            path.chmod(0)
        for record in raw:
            split = (
                "train"
                if part == "train"
                else "final"
                if part == "test"
                else "calibration"
                if int(digest(["cycle14-component", record["title"]]), 16) % 2 == 0
                else "development"
            )
            groups[split].append(record)
    corpus, labels, manifest = {}, {}, []
    for split, cap in CAPS.items():
        corpus[split] = []
        for raw in sorted(
            groups[split], key=lambda r: digest(["cycle14-component", r["title"]])
        ):
            row, gold = pack(raw)
            if row["source"] in sources:
                excluded[split + "_exposed_source"] += 1
                continue
            duplicate = near.match(row["text"]) or seen.match(row["text"])
            if duplicate:
                excluded[split + "_" + duplicate] += 1
                continue
            repeated, ambiguous = clean_labels(gold)
            if ambiguous:
                excluded[split + "_ambiguous_identity_source"] += 1
                continue
            if len(corpus[split]) == cap:
                excluded[split + "_hash_cap"] += 1
                continue
            excluded[split + "_duplicate_entries_removed"] += repeated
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
    return finish(
        root,
        "component",
        corpus,
        labels,
        manifest,
        dict(
            source="https://github.com/tonytan48/Re-DocRED",
            revision="ccfb54f5ddf5836027c87badda10f6dfc56efaac",
            source_sha256=SOURCE_HASHES,
            prior_cohort_sha256=previous_hashes,
            requested=CAPS,
            exclusions=dict(excluded),
            annotation_scope="Human entity clusters and relations only; duplicates removed and ambiguous exact-span identities excluded before locking",
            license="MIT repository; Wikipedia/Wikidata text outside Git",
        ),
    )


def download_up():
    destination = Path(".semantic/cycle-11/sources/up-english")
    destination.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for part in ("train", "dev", "test"):
        name = f"en_ewt-up-{part}.conllu"
        path = destination / name
        if not path.exists():
            url = f"https://raw.githubusercontent.com/UniversalPropositions/UP-1.0/{UP_REV}/UP_English-EWT/{name}"
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read(25 * 1024 * 1024)
            assert (
                hashlib.sha1(
                    b"blob " + str(len(data)).encode() + b"\0" + data
                ).hexdigest()
                == UP_BLOBS[part]
            )
            path.write_bytes(data)
        data = path.read_bytes()
        assert (
            hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
            == UP_BLOBS[part]
        )
        hashes[name] = sha(path)
    return destination, hashes


def up_rows(path):
    for block in path.read_text().split("\n\n"):
        comments = {}
        tokens = []
        for line in block.splitlines():
            if line.startswith("# ") and " = " in line:
                k, v = line[2:].split(" = ", 1)
                comments[k] = v
            elif line and not line.startswith("#"):
                fields = line.split("\t")
                if fields[0].isdigit():
                    tokens.append(fields)
        if not tokens:
            continue
        source = re.sub(r"-\d+$", "", comments.get("sent_id", ""))
        yield comments, tokens, source


def build_roles(root):
    directory, hashes = download_up()
    groups = defaultdict(list)
    excluded = Counter()
    seen_docs = set()
    for n in (11, 12, 13):
        prior_roles = json.loads(
            Path(f".semantic/cycle-{n}/role-corpus.json").read_text()
        )
        seen_docs.update(r["source"] for rows in prior_roles.values() for r in rows)
    near, _, _ = previous()
    seen = NearIndex()
    for part in ("train", "dev", "test"):
        for comments, tokens, source in up_rows(directory / f"en_ewt-up-{part}.conllu"):
            if (
                comments.get("propbank")
                or not source
                or any(len(t) < 11 for t in tokens)
            ):
                excluded[part + "_missing_annotation"] += 1
                continue
            split = (
                "train"
                if part == "train"
                else "final"
                if part == "test"
                else "calibration"
                if int(digest(["cycle14-role", source]), 16) % 2 == 0
                else "development"
            )
            groups[split].append((comments, tokens, source))
    corpus, labels, manifest = {}, {}, []
    for split, cap in ROLE_CAPS.items():
        corpus[split] = []
        source_counts = Counter()
        for comments, tokens, source in sorted(
            groups[split], key=lambda r: digest(["cycle14-role", r[0]["sent_id"]])
        ):
            if source in seen_docs:
                excluded[split + "_cross_split_source"] += 1
                continue
            if source_counts[source] >= 1:
                excluded[split + "_document_cap"] += 1
                continue
            text = ""
            offsets = []
            for t in tokens:
                if text:
                    text += " "
                offsets.append([len(text), len(text) + len(t[1])])
                text += t[1]
            if near.match(text) or seen.match(text):
                excluded[split + "_duplicate"] += 1
                continue
            triggers = [i for i, t in enumerate(tokens) if t[10] != "_"]
            if any(len(t) != 11 + len(triggers) for t in tokens):
                excluded[split + "_column_mismatch"] += 1
                continue
            if len(corpus[split]) == cap:
                excluded[split + "_hash_cap"] += 1
                continue
            events = []
            for column, ti in enumerate(triggers):
                args = [
                    dict(head=offsets[i], role=t[11 + column])
                    for i, t in enumerate(tokens)
                    if t[11 + column] not in {"_", "V", "C-V"}
                ]
                events.append(
                    dict(
                        trigger=offsets[ti],
                        roleset=tokens[ti][10],
                        pos=tokens[ti][3],
                        arguments=args,
                    )
                )
            identifier = "up-ewt:" + digest(comments["sent_id"])
            row = dict(id=identifier, source=source, text=text, split=split)
            gold = dict(
                events=events,
                tokens=[
                    dict(span=o, pos=t[3], head=int(t[6]), dependency=t[7])
                    for o, t in zip(offsets, tokens)
                ],
            )
            if split == "final":
                labels[identifier] = gold
            else:
                row["labels"] = gold
            corpus[split].append(row)
            seen.add(text)
            source_counts[source] += 1
            manifest.append(
                dict(
                    id=identifier,
                    split=split,
                    source_hash=digest(source),
                    context_hash=digest(normalized(text)),
                )
            )
        seen_docs.update(source_counts)
    return finish(
        root,
        "role",
        corpus,
        labels,
        manifest,
        dict(
            source="https://github.com/UniversalPropositions/UP-1.0",
            revision=UP_REV,
            source_sha256=hashes,
            requested=ROLE_CAPS,
            exclusions=dict(excluded),
            license="UP-1.0 CDLA-Sharing-1.0; upstream English PropBank CC BY-SA 4.0 and UD EWT attribution/share-alike; raw data stays outside Git",
            annotation_scope="English human PropBank roles converted onto UD dependency heads, not full original argument spans or independent contextual graphs",
            preprocessing="Space-joined original token surfaces; exact offsets into this recorded text; multiword range lines excluded, integer component tokens retained",
            missing_labels="Documented no-up/mismatched rows excluded and counted; unannotated predicates are not certified negatives",
        ),
    )


def finish(root, name, corpus, labels, manifest, details):
    prior = json.loads(Path(f".semantic/cycle-13/{name}-corpus.json").read_text())
    for split in ("train", "calibration", "development"):
        pool = prior[split]
        if name == "role" and split == "train":
            pool = [
                r
                for n in (11, 12, 13)
                for r in json.loads(
                    Path(f".semantic/cycle-{n}/role-corpus.json").read_text()
                )["train"]
            ]
        unique = {r["source"]: r for r in pool}
        cap = 256 if split == "train" else 48
        corpus[split] = sorted(
            unique.values(), key=lambda r: digest(["cycle14-reuse", r["id"]])
        )[:cap]
        for row in corpus[split]:
            manifest.append(
                dict(
                    id=row["id"],
                    split=split,
                    source_hash=digest(row["source"]),
                    context_hash=digest(normalized(row["text"])),
                    exposure="legitimate prior " + split,
                )
            )
    # Exposed final sources are retained only as explicitly named regression controls.
    exposed = Path(f".semantic/cycle-13/{name}-final-labels.json")
    exposed.chmod(0o600)
    try:
        prior_gold = json.loads(exposed.read_text())
    finally:
        exposed.chmod(0)
    corpus["regression"] = [
        dict(r, split="regression", labels=prior_gold[r["id"]]) for r in prior["final"]
    ]
    details["requested"] = {
        "train": 256,
        "calibration": 48,
        "development": 48,
        "final": 96,
    }
    details["exposure"] = (
        "Reuse legitimate earlier train/calibration/development, never prior final for fitting. Cycle13 finals are regression only. Fresh final excludes all prior exposed source groups and near duplicates."
    )
    details["confirmatory_available"] = len(corpus["final"]) >= 30
    for suffix, data in [
        ("corpus", corpus),
        ("final-labels", labels),
        ("manifest", manifest),
    ]:
        save(root / f"{name}-{suffix}.json", data)
    lock = dict(
        details,
        counts={s: len(r) for s, r in corpus.items()},
        groups={s: len({r["source"] for r in rows}) for s, rows in corpus.items()},
        artifacts={
            f"{name}-{suffix}.json": sha(root / f"{name}-{suffix}.json")
            for suffix in ("corpus", "final-labels", "manifest")
        },
        full_semantic_gate="BLOCKED_ANNOTATION",
        independent_reviewed_messages=0,
        independent_reviewed_sequences=0,
        deduplication="Source grouping, normalized full text and five-token Jaccard >=.8 versus prior exposed contexts and within cohort",
    )
    save(root / f"{name}-data-lock.json", lock)
    (root / f"{name}-final-labels.json").chmod(0)
    print(
        json.dumps(
            dict(
                dataset=name,
                counts=lock["counts"],
                groups=lock["groups"],
                exclusions=lock["exclusions"],
                artifacts=lock["artifacts"],
            )
        ),
        flush=True,
    )
    return lock


def build(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "component-corpus.json").exists():
        raise FileExistsError("Immutable corpus exists")
    build_components(root)
    build_roles(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=str(ROOT))
    build(p.parse_args().root)
