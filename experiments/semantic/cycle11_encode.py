"""Cache first, shared full-context forwards for atom and relation feature pools."""

import argparse
import json
import time
import shutil
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np

from perception.atom_lattice import LatticeExtractor, occurrence
from perception.contextual import RankedLattice
from perception.composition import RoleLattice
from perception.context_relations import bounded_pairs, relation_rows
from perception.independent_encoder import IndependentEncoder
from perception.late_chunking import ContextEncoder
from .cycle4_corpus import save
from .cycle8_corpus import sha
from .cycle11_common import ROOT, cohort, message


def prepare(row, base, rankers):
    msg = message(row)
    doc, original, _, _ = base.extract(msg)
    spans = {r["id"]: r for r in original}
    arms = {}
    for name, ranker in rankers.items():
        ranker.nlp = base.nlp
        _, selected, _, _ = ranker.extract(msg)
        endpoints = [
            r
            for r in selected
            if set(r["kinds"])
            & {"ENTITY", "NOUN_PHRASE", "PROPN", "NOUN", "PRON", "WINDOW"}
        ]
        arms[name] = endpoints
        spans.update({r["id"]: r for r in endpoints})
    # First mention per gold entity isolates classification at oracle endpoints.
    gold = []
    for cluster in row["labels"]["clusters"]:
        mention = min(cluster["mentions"], key=lambda m: (m["start"], m["end"]))
        char = doc.char_span(mention["start"], mention["end"], alignment_mode="expand")
        r = occurrence(
            msg,
            [[mention["start"], mention["end"]]],
            ["NOUN_PHRASE"],
            char.root.i if char else None,
        )
        gold.append(r)
        spans[r["id"]] = r
    arms["gold"] = gold
    # All annotated mentions provide paired contextual atom views, not type labels.
    mention_views = []
    for ci, cluster in enumerate(row["labels"]["clusters"]):
        for m in cluster["mentions"]:
            r = occurrence(msg, [[m["start"], m["end"]]], ["GOLD_SPAN"])
            spans.setdefault(r["id"], r)
            mention_views.append(
                dict(id=r["id"], entity=ci, components=r["components"])
            )
    specs = {}
    for arm, endpoints in arms.items():
        pairs, counts = bounded_pairs(endpoints)
        auxiliary, lookup = relation_rows(msg, doc, endpoints, pairs)
        spans.update({r["id"]: r for r in auxiliary})
        specs[arm] = dict(rows=endpoints, pairs=pairs, lookup=lookup, counts=counts)
    return list(spans.values()), specs, mention_views


def run(split, output, limit=None, verification=False, reuse=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows = cohort(split)
    if limit is not None:
        rows = rows[:limit]
    base = LatticeExtractor(max_spans=512)
    rankers = {
        name: RankedLattice(name, 64)
        for name in ("syntactic", "hierarchical", "ranked", "redundancy", "fixed")
    }
    rankers["role"] = RoleLattice("role", 64)
    encoders = {
        "bge": ContextEncoder(
            ".semantic/cycle-4/models/1",
            output / "bge-views",
            ROOT,
            verification=verification,
        ),
        "mxbai": IndependentEncoder(
            ".semantic/cycle-4/models/2",
            output / "mxbai-views",
            ROOT,
            verification=verification,
        ),
    }
    began = time.perf_counter()
    records = []
    for index, row in enumerate(rows):
        if reuse and (Path(reuse) / (str(index) + ".json")).exists():
            previous = json.loads((Path(reuse) / (str(index) + ".json")).read_text())
            summary_path = Path(reuse) / "summary.json"
            old_summary = json.loads(
                (
                    summary_path
                    if summary_path.exists()
                    else ROOT / "neural-training-recovery.json"
                ).read_text()
            )
            contracts = {
                name: asdict(enc.contracts["mean-prefix"])
                for name, enc in encoders.items()
            }
            if (
                old_summary["split"] != split
                or old_summary["contracts"] != contracts
                or previous["id"] != row["id"]
                or sha(Path(reuse) / (str(index) + ".npz")) != previous["array_sha256"]
            ):
                raise ValueError("Reusable view cache contract mismatch")
            os.link(Path(reuse) / (str(index) + ".npz"), output / (str(index) + ".npz"))
            previous["reused_from"] = str(reuse)
            save(output / (str(index) + ".json"), previous)
            records.append(previous)
            continue
        spans, specs, mentions = prepare(row, base, rankers)
        encoded = {}
        costs = {}
        failures = []
        for model, encoder in encoders.items():
            encoder.load()
            tokenized = encoder.tokenizer(
                row["text"],
                add_special_tokens=False,
                return_offsets_mapping=True,
                truncation=False,
            )
            covered = {i for a, b in tokenized["offset_mapping"] for i in range(a, b)}
            missing = sorted(
                {
                    i
                    for r in spans
                    for a, b in r["components"]
                    for i in range(a, b)
                    if not row["text"][i].isspace() and i not in covered
                }
            )
            if missing:
                failures.append(
                    dict(
                        model=model,
                        indices=missing,
                        codepoints=[hex(ord(row["text"][i])) for i in missing],
                    )
                )
        if failures:
            record = dict(
                id=row["id"],
                index=index,
                rows=spans,
                specs=specs,
                mentions=mentions,
                costs={},
                failure="TOKENIZER_OFFSET_COVERAGE",
                details=failures,
                new_forwards=0,
            )
            save(output / (str(index) + ".json"), record)
            records.append(record)
            print(
                json.dumps(
                    dict(index=index, status=record["failure"], details=failures)
                ),
                flush=True,
            )
            continue
        for model, encoder in encoders.items():
            vectors, receipt = encoder.encode(row["text"], spans)
            encoded[model] = vectors["mean-prefix"]
            costs[model] = receipt
        path = output / (str(index) + ".npz")
        np.savez_compressed(path, **encoded)
        record = dict(
            id=row["id"],
            index=index,
            rows=spans,
            specs=specs,
            mentions=mentions,
            costs=costs,
            array_sha256=sha(path),
        )
        save(output / (str(index) + ".json"), record)
        records.append(record)
        if index % 8 == 0:
            print(
                json.dumps(
                    dict(
                        split=split,
                        completed=index + 1,
                        seconds=time.perf_counter() - began,
                    )
                ),
                flush=True,
            )
    summary = dict(
        split=split,
        documents=len(rows),
        successful_documents=sum(not r.get("failure") for r in records),
        failed_documents=[
            dict(id=r["id"], index=r["index"], failure=r["failure"])
            for r in records
            if r.get("failure")
        ],
        seconds=time.perf_counter() - began,
        cache_reused=bool(reuse),
        reused_documents=sum("reused_from" in r for r in records),
        corpus_sha256=sha(ROOT / "component-corpus.json"),
        contracts={
            name: asdict(enc.contracts["mean-prefix"]) for name, enc in encoders.items()
        },
        counts={
            name: dict(
                forwards=enc.forward_calls,
                sequences=enc.encoded_sequences,
                tokens=enc.tokens,
            )
            for name, enc in encoders.items()
        },
        artifact_pairs=sum(len(r["mentions"]) for r in records if not r.get("failure")),
    )
    save(output / "summary.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["train", "development", "final"], required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--verification", action="store_true")
    p.add_argument("--reuse")
    a = p.parse_args()
    run(a.split, a.output, a.limit, a.verification, a.reuse)
