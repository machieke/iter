"""One cached token context supplies automatic, oracle and relation pools."""

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from perception.context_relations import bounded_pairs, relation_rows
from perception.contextual import RankedLattice
from perception.lazy_encoder import LazyContextEncoder
from perception.registration_lattice import (
    ENTITY,
    RegistrationLattice,
    registered_occurrence,
)
from perception.registration_relations import CANDIDATE_CONTRACT, relation_candidates
from .cycle4_corpus import save
from .cycle8_corpus import sha
from .cycle13_common import ROOT, cohort, message


def run(split, output, limit=None, reuse=None, verification=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    data = cohort(split)
    if limit is not None:
        data = data[:limit]
    decision = json.loads(
        Path(
            "docs/semantic-perception/cycle-13-registration-selection.json"
        ).read_text()
    )
    extractor = RegistrationLattice(decision["policy"], decision["cap"])
    baseline = RankedLattice("ranked", 64)
    enc = LazyContextEncoder(
        ".semantic/cycle-4/models/1", output / "views", ROOT, verification=verification
    )
    records = []
    began = time.perf_counter()
    for index, row in enumerate(data):
        header = Path(reuse) / f"{index}.json" if reuse else None
        if header is not None and header.exists():
            old = json.loads(header.read_text())
            assert old["id"] == row["id"] and old["contract"] == asdict(
                enc.contracts["mean-prefix"]
            )
            assert old.get("candidate_contract") == CANDIDATE_CONTRACT
            if old.get("array_sha256"):
                assert sha(Path(reuse) / f"{index}.npz") == old["array_sha256"]
                os.link(Path(reuse) / f"{index}.npz", output / f"{index}.npz")
            old["reused_from"] = str(reuse)
            save(output / f"{index}.json", old)
            records.append(old)
            continue
        m = message(row)
        started = time.perf_counter()
        before = (enc.forward_calls, enc.tokens)
        doc, registered, _, admission = extractor.extract(m)
        baseline.nlp = extractor.nlp
        _, base, _, _ = baseline.extract(m)
        base = [
            registered_occurrence(m, r["components"], r["kinds"], r["head"])
            for r in base
        ]
        arms = {
            "selected": [r for r in registered if set(r["kinds"]) & ENTITY],
            "baseline": [r for r in base if set(r["kinds"]) & ENTITY],
        }
        gold = []
        mentions = []
        rows = {r["id"]: r for r in registered + base}
        for ci, cluster in enumerate(row["labels"]["clusters"]):
            first = min(cluster["mentions"], key=lambda x: (x["start"], x["end"]))
            for mention in cluster["mentions"]:
                r = registered_occurrence(
                    m, [[mention["start"], mention["end"]]], ["NOUN_PHRASE"]
                )
                rows.setdefault(r["id"], r)
                mentions.append(dict(id=r["id"], entity=ci, components=r["components"]))
                if mention == first:
                    gold.append(r)
        arms["gold"] = gold
        specs = {}
        failure = None
        cost = {}
        try:
            key, preparation = enc.prepare(row["text"])
            initial = list(rows.values())
            outputs, pooling = enc.pool(key, initial)
            vectors = {r["id"]: v for r, v in zip(initial, outputs["mean-prefix"])}
            for arm, endpoints in arms.items():
                if arm in {"baseline", "gold"}:
                    pairs, counts = bounded_pairs(endpoints)
                    candidates = {arm: (pairs, counts)}
                else:
                    byid = {r["id"]: i for i, r in enumerate(endpoints)}
                    candidates = {}
                    for policy in [
                        "ranked",
                        "local",
                        "cross-sentence",
                        "semantic",
                        "union",
                    ]:
                        triples, counts = relation_candidates(
                            doc, registered, policy, vectors
                        )
                        candidates[policy] = (
                            [(byid[a], byid[b]) for a, b, _ in triples],
                            counts,
                        )
                for name, (pairs, counts) in candidates.items():
                    auxiliary, lookup = relation_rows(m, doc, endpoints, pairs)
                    for r in auxiliary:
                        rows.setdefault(r["id"], r)
                    specs[name] = dict(
                        rows=endpoints, pairs=pairs, lookup=lookup, counts=counts
                    )
            extra = [r for r in rows.values() if r["id"] not in vectors]
            extra_vectors, extra_pooling = enc.pool(key, extra)
            vectors.update(
                {r["id"]: v for r, v in zip(extra, extra_vectors["mean-prefix"])}
            )
            ordered = list(rows.values())
            array = np.asarray([vectors[r["id"]] for r in ordered])
            np.savez_compressed(output / f"{index}.npz", bge=array)
            cost = dict(
                preparation=preparation,
                pooling=pooling,
                auxiliary_pooling=extra_pooling,
                new_forwards=enc.forward_calls - before[0],
                tokens=enc.tokens - before[1],
                seconds=time.perf_counter() - started,
            )
        except Exception as error:
            failure = type(error).__name__ + ": " + str(error)
            ordered = list(rows.values())
            cost = dict(
                new_forwards=enc.forward_calls - before[0],
                tokens=enc.tokens - before[1],
                seconds=time.perf_counter() - started,
            )
        record = dict(
            id=row["id"],
            index=index,
            rows=ordered,
            specs=specs,
            mentions=mentions,
            admission=admission,
            failure=failure,
            cost=cost,
            contract=asdict(enc.contracts["mean-prefix"]),
            candidate_contract=CANDIDATE_CONTRACT,
            array_sha256=sha(output / f"{index}.npz") if not failure else None,
        )
        records.append(record)
        save(output / f"{index}.json", record)
        print(
            json.dumps(
                dict(
                    completed=index + 1,
                    split=split,
                    failure=failure,
                    seconds=cost["seconds"],
                )
            ),
            flush=True,
        )
    save(
        output / "summary.json",
        dict(
            split=split,
            documents=len(data),
            successful_documents=sum(not r["failure"] for r in records),
            failed_documents=[
                dict(id=r["id"], index=r["index"], failure=r["failure"])
                for r in records
                if r["failure"]
            ],
            counts=dict(
                forwards=enc.forward_calls,
                sequences=enc.encoded_sequences,
                tokens=enc.tokens,
            ),
            seconds=time.perf_counter() - began,
            reused_documents=sum("reused_from" in r for r in records),
            contract=asdict(enc.contracts["mean-prefix"]),
            cache_bytes=sum(v[3] for v in enc.contexts.values()),
            evictions=enc.evictions,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["train", "development", "final"], required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--reuse")
    p.add_argument("--verification", action="store_true")
    a = p.parse_args()
    run(a.split, a.output, a.limit, a.reuse, a.verification)
