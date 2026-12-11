"""Pinned local FastCoref, exact offsets and bounded tentative native links."""

import argparse
import json
import os
import time
from pathlib import Path

from perception.atom_lattice import occurrence, occurrence_atoms
from perception.atom_pipeline import AtomPipeline, seed_atoms
from perception.atomspace import AtomSpace, identity
from perception.scheduling import Budget
from .cycle4_corpus import save
from .cycle8_corpus import sha
from .cycle8_resources import check_lease
from .cycle9_evaluate import score
from .cycle10_graphs import cluster_scores
from .cycle11_common import cohort, message, ROOT
from .cycle11_evaluate import aggregate

ASSETS = Path(".semantic/cycle-7/observation-models/biu-nlp--f-coref")


def run(split, output, runtime, limit=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    assets = json.loads((ASSETS / "asset-lock.json").read_text())
    for asset in assets["files"]:
        if sha(ASSETS / asset["name"]) != asset["sha256"]:
            raise ValueError("Pinned FastCoref asset mismatch")
    check_lease(ROOT)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import spacy
    from fastcoref import FCoref

    torch.set_num_threads(2)
    began = time.perf_counter()
    model = FCoref(
        model_name_or_path=str(ASSETS),
        device="cpu",
        nlp=spacy.blank("en"),
        enable_progress_bar=False,
    )
    forwards = []

    def hook(module, args, kwargs):
        ids = args[0] if args else kwargs.get("input_ids")
        forwards.append(
            dict(
                sequences=int(ids.shape[0]) if ids is not None else None,
                padded_tokens=int(ids.numel()) if ids is not None else None,
            )
        )

    handle = model.model.base_model.register_forward_pre_hook(hook, with_kwargs=True)
    rows = cohort(split)
    if limit:
        rows = rows[:limit]
    records = []
    for index, row in enumerate(rows):
        check_lease(ROOT)
        start = time.perf_counter()
        before = len(forwards)
        failure = None
        clusters = []
        try:
            prediction = model.predict([row["text"]], max_tokens_in_batch=512)[0]
            clusters = prediction.get_clusters(as_strings=False)
            owner = {}
            for c, cluster in enumerate(clusters):
                for a, b in cluster:
                    if (
                        not 0 <= a < b <= len(row["text"])
                        or not row["text"][a:b].strip()
                    ):
                        raise ValueError("Model offset outside original source")
                    if (a, b) in owner and owner[a, b] != c:
                        raise ValueError(
                            "Model assigns one occurrence to multiple clusters"
                        )
                    owner[a, b] = c
        except Exception as error:
            owner = {}
            failure = type(error).__name__ + ": " + str(error)
        selected = sorted(owner)[:64]
        msg = message(row)
        with AtomSpace(output / "stores" / str(index), runtime) as space:
            space.apply("seed", seed_atoms())
            AtomPipeline(space).run(msg, Budget(60, 1), 0)
            atoms = []
            for span in selected:
                r = occurrence(msg, [list(span)], ["ENTITY", "MODEL_MENTION"])
                ref = identity("fcoref-candidate", msg.message_id, owner[span])
                own = identity("fcoref-nil", msg.message_id, r["id"])
                atoms.extend(occurrence_atoms(r, "fastcoref-2.1.6"))
                atoms.extend(
                    [
                        [
                            "Referent",
                            ref,
                            msg.conversation_id,
                            ref,
                            "PROVISIONAL_MODEL",
                        ],
                        [
                            "Referent",
                            own,
                            msg.conversation_id,
                            r["id"],
                            "PROVISIONAL_NIL",
                        ],
                        ["Reference", r["id"], ref, "TENTATIVE_MODEL", msg.message_id],
                        [
                            "Proposal",
                            identity("fcoref-alternative", r["id"]),
                            "IDENTITY_ALTERNATIVES",
                            r["id"],
                            [ref, own, "NIL"],
                            "NO_PERMANENT_COMMIT",
                        ],
                    ]
                )
            space.apply("model-candidates", atoms)
            metrics = score(space, row["labels"])
            metrics["clusters"] = cluster_scores(space, row["labels"])
            assert not space.atoms("Active")
            record = dict(
                id=row["id"],
                source=row["source"],
                arm="learned64",
                **metrics,
                failure=failure,
                selected_mentions=len(selected),
                emitted_mentions=len(owner),
                omitted_mentions=max(0, len(owner) - 64),
                raw_clusters=clusters,
                seconds=time.perf_counter() - start,
                forwards=forwards[before:],
            )
            records.append(record)
            save(output / f"{index}.json", record)
    handle.remove()
    save(
        output / "results.json",
        dict(
            split=split,
            summary=aggregate(records, "arm", ["span", "coreference", "relation"]),
            records=records,
            seconds=time.perf_counter() - began,
            forward_calls=len(forwards),
            assets=assets,
            span_budget=64,
            selection="Earliest distinct model mentions in source order; no gold-assisted pruning",
            precision="float32",
            threads=2,
            scope="Learned within-document coreference candidates, native readback; not SRL or permanent identity commitment",
        ),
    )
    print(
        json.dumps(
            dict(
                documents=len(records),
                forward_calls=len(forwards),
                seconds=time.perf_counter() - began,
            )
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["development", "final"], default="development")
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--runtime", default="/tmp/iter-cycle5-petta-clean-akvg6w11")
    a = p.parse_args()
    run(a.split, a.output, a.runtime, a.limit)
