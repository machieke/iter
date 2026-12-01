"""Fresh authored evidence sequences, separate from natural WSD and WiC results."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from perception.calibration import fit_regularized_calibrator
from perception.contracts import UNKNOWN, Message, SemanticSpan, digest, record
from perception.evidence import (
    EvidenceLedger,
    EvidencePacket,
    QualifierCoreferenceAdapter,
)
from perception.memory import WorkingMemory
from perception.representations import LocalEmbeddingEncoder

from .cycle4 import scores
from .cycle4_corpus import save
from .cycle4_extra import cached
from .cycle4_extract import contract_for
from .research_cycle import examples_from_scores

# Each sense has an independent definition and two authored evidence clauses.
FIXTURES = [
    (
        "pitch",
        (
            "a thrown baseball delivery",
            "The catcher received it behind home plate.",
            "The batter swung and missed.",
        ),
        (
            "the perceived highness of a sound",
            "The singer raised the note by an octave.",
            "The tuner measured its frequency.",
        ),
    ),
    (
        "pupil",
        (
            "a person taught by a teacher",
            "The teacher assigned it homework.",
            "It attended the classroom lesson.",
        ),
        (
            "the opening in the iris of an eye",
            "It narrowed in the bright light.",
            "The iris surrounded the dark opening.",
        ),
    ),
    (
        "crane",
        (
            "a long-necked wading bird",
            "It nested beside the marsh.",
            "Its feathered wings spread wide.",
        ),
        (
            "a machine that lifts heavy loads",
            "Its cable lifted the steel beam.",
            "The operator rotated the boom.",
        ),
    ),
    (
        "seal",
        (
            "a marine mammal with flippers",
            "It dived from the ice for fish.",
            "Its flippers splashed in the sea.",
        ),
        (
            "a stamp that authenticates a document",
            "The clerk pressed it into wax.",
            "Its impression authenticated the document.",
        ),
    ),
    (
        "mole",
        (
            "a small burrowing mammal",
            "It tunneled beneath the lawn.",
            "Its forefeet pushed soil to the surface.",
        ),
        (
            "a secret infiltrator within an organization",
            "It passed classified files to a foreign handler.",
            "Counterintelligence investigated the employee.",
        ),
    ),
    (
        "club",
        (
            "an association of people with a shared interest",
            "Its members elected a new treasurer.",
            "They paid annual membership dues.",
        ),
        (
            "a heavy stick used as a weapon",
            "It struck the shield with a wooden head.",
            "The fighter gripped its handle.",
        ),
    ),
    (
        "organ",
        (
            "a part of the body with a biological function",
            "The surgeon prepared it for transplantation.",
            "Blood vessels supplied its living tissue.",
        ),
        (
            "a keyboard musical instrument with pipes",
            "The musician pulled a stop and pressed the keys.",
            "Air sounded through the church pipes.",
        ),
    ),
    (
        "date",
        (
            "a calendar day identified by month and year",
            "The meeting was scheduled for that day.",
            "The calendar showed the appointment.",
        ),
        (
            "a sweet edible palm fruit",
            "It ripened on a palm in the orchard.",
            "The cook removed its stone before eating.",
        ),
    ),
]


def fixtures():
    rows, inventory = [], []
    for wi, (word, *senses) in enumerate(FIXTURES):
        candidate_ids = [f"authored:{word}:{i}" for i in range(2)]
        for i, sense in enumerate(senses):
            text = word + ": " + sense[0]
            inventory.append(
                dict(
                    concept_id=candidate_ids[i],
                    id=candidate_ids[i],
                    expression=word,
                    aliases=[word],
                    text=text,
                    start=0,
                    end=len(word),
                )
            )
        for original in range(2):
            a, b = original, 1 - original
            clauses = [
                ("ambiguous", f"The {word} was mentioned.", None),
                ("clue", senses[a][1], candidate_ids[a]),
                ("corroboration", senses[a][2], candidate_ids[a]),
                ("repeat", senses[a][2], candidate_ids[a]),
                ("conflict", senses[b][1], None),
                (
                    "correction",
                    "Correction: the earlier description was mistaken. " + senses[b][1],
                    candidate_ids[b],
                ),
                (
                    "negation",
                    "It was not described accurately before. " + senses[b][2],
                    candidate_ids[b],
                ),
                (
                    "modality",
                    "Reportedly, " + senses[b][1][0].lower() + senses[b][1][1:],
                    candidate_ids[b],
                ),
                (
                    "unknown",
                    "The word labels a new technical category whose meaning is unspecified.",
                    UNKNOWN,
                ),
            ]
            history = []
            sequence = f"{word}:{original}"
            for step, (stage, text, target) in enumerate(clauses):
                observation = f"{sequence}:{2 if stage == 'repeat' else step}"
                if stage != "repeat":
                    history.append(text)
                context = " ".join(history)
                rows.append(
                    dict(
                        id=f"{sequence}:{step}",
                        sequence=sequence,
                        expression=word,
                        split="calibration" if wi < 4 else "evaluation",
                        candidate_ids=candidate_ids,
                        target=target,
                        stage=stage,
                        observation=observation,
                        step=step,
                        text=context,
                        start=4,
                        end=4 + len(word),
                        clue=word + ": " + text,
                        message=text,
                        polarity="negative" if stage == "negation" else "positive",
                        modality="qualified" if stage == "modality" else "asserted",
                    )
                )
    return rows, inventory


def distribution(memory):
    return {h.candidate_concept_id: h.probability for h in memory.hypotheses["mention"]}


def replay(rows, examples, fitted, mode):
    memories, ledgers, outputs = {}, {}, []
    latency, drift, auto = [], [], []
    adapter = QualifierCoreferenceAdapter()
    for row, example in zip(rows, examples):
        key = row["sequence"]
        if key not in memories:
            memories[key] = WorkingMemory(unknown_prior=fitted.unknown_prior)
            ledgers[key] = EvidenceLedger(memories[key], [fitted.calibration_id])
            ledgers[key].activate("mention", example["candidates"])
        memory, ledger = memories[key], ledgers[key]
        message = Message(
            row["id"],
            "authored",
            "speaker-A",
            "2026-12-01T00:00:00Z",
            row["message"],
            key,
        )
        target = SemanticSpan(
            "mention",
            row["id"],
            0,
            len(row["expression"]),
            row["expression"],
            "CONCEPT",
        )
        annotations = adapter.extract(message, [target])
        auto.append(
            dict(
                id=row["id"],
                polarity_correct=annotations["polarity"] == row["polarity"],
                modality_correct=annotations["modality"] == row["modality"],
                correction_correct=annotations["correction_cue"]
                == (row["stage"] == "correction"),
                unresolved_coreference=sum(
                    h["unresolved"] for h in annotations["coreference_hypotheses"]
                ),
            )
        )
        start = time.monotonic()
        if row["stage"] != "ambiguous":
            retracts = (
                [k for k, p in ledger.packets.items() if k not in ledger.retired]
                if row["stage"] == "correction" and mode != "snapshot"
                else []
            )
            if mode == "automatic" and annotations["correction_cue"]:
                retracts = [k for k in ledger.packets if k not in ledger.retired]
            # With unresolved automatic coreference, preserve the existing
            # distribution; do not silently turn a nearest mention into a fact.
            unresolved = mode == "automatic" and any(
                h["unresolved"] for h in annotations["coreference_hypotheses"]
            )
            if not unresolved:
                # All clues from this speaker share a correlation group. This
                # conservatively pools dependent clues instead of multiplying them.
                group = "snapshot" if mode == "snapshot" else "same-speaker-context"
                obs = (
                    [row["observation"]]
                    if mode != "snapshot"
                    else sorted(
                        {
                            r["observation"]
                            for r in rows
                            if r["sequence"] == key and r["step"] <= row["step"]
                        }
                    )
                )
                packet = EvidencePacket(
                    "mention",
                    obs,
                    "speaker-A",
                    "2026-12-01T00:00:00Z",
                    fitted.likelihoods(example["candidates"]),
                    fitted.calibration_id,
                    group,
                    likelihood_confidence=0.5,
                    source_reliability=0.5,
                    kind="snapshot" if mode == "snapshot" else "clue",
                    polarity=annotations["polarity"]
                    if mode == "automatic"
                    else row["polarity"],
                    modality=annotations["modality"]
                    if mode == "automatic"
                    else row["modality"],
                    scope=dict(
                        method="gold-authored"
                        if mode != "automatic"
                        else "whole-message-hypothesis"
                    ),
                    coreference_hypotheses=annotations["coreference_hypotheses"]
                    if mode == "automatic"
                    else [dict(span_id="mention", annotation="gold")],
                    retracts=retracts,
                )
                # Repeated input reuses the exact observation and likelihood. Its
                # kind/scope do not change with the sequence's reporting stage.
                ledger.apply(packet, example["candidates"])
        prediction = distribution(memory)
        if row["stage"] == "repeat":
            drift.append(max(abs(prediction[c] - outputs[-1][c]) for c in prediction))
        latency.append(time.monotonic() - start)
        restored = WorkingMemory.restore(memory.snapshot())
        ledger = EvidenceLedger.restore(restored, ledger.snapshot())
        memories[key], ledgers[key] = restored, ledger
        outputs.append(prediction)
    result = {}
    for stage in sorted({r["stage"] for r in rows}):
        ids = [
            i
            for i, r in enumerate(rows)
            if r["split"] == "evaluation" and r["stage"] == stage
        ]
        labelled = [i for i in ids if rows[i]["target"] is not None]
        result[stage] = dict(
            count=len(ids),
            accuracy=float(
                np.mean(
                    [
                        max(outputs[i], key=outputs[i].get) == rows[i]["target"]
                        for i in labelled
                    ]
                )
            )
            if labelled
            else None,
            mean_entropy=float(
                np.mean(
                    [
                        -sum(p * np.log(max(p, 1e-300)) for p in outputs[i].values())
                        for i in ids
                    ]
                )
            ),
        )
    return dict(
        stages=result,
        replay_drift=max(drift, default=0),
        latency_p50=float(np.quantile(latency, 0.5)),
        latency_p95=float(np.quantile(latency, 0.95)),
        memory_bytes=sum(len(json.dumps(m.snapshot())) for m in memories.values()),
        packet_count=sum(len(l.packets) for l in ledgers.values()),
        automatic_annotations=auto,
        conditional_independence_assumed=False,
        coreference="unresolved automatic alternatives"
        if mode == "automatic"
        else "gold-authored",
        restart_every_step=True,
    )


def run(root, model):
    root = Path(root)
    rows, inventory = fixtures()
    selected = json.loads((root / "selection-lock.json").read_text())["selected_views"][
        str(model)
    ]
    encoder = LocalEmbeddingEncoder(
        str(root / "models" / str(model)), contract_for(root, model, *selected)
    )
    prototype, _ = cached(
        encoder, inventory, root / "incremental-cache" / f"prototypes-{model}"
    )
    result = dict(
        authored=True,
        natural_generalization_established=False,
        fixture_hash=digest([rows, inventory]),
        model=model,
        methods={},
    )
    for kind in ("snapshot", "clue"):
        items = (
            rows
            if kind == "snapshot"
            else [dict(text=r["clue"], start=0, end=len(r["expression"])) for r in rows]
        )
        values, times = cached(
            encoder, items, root / "incremental-cache" / f"{kind}-{model}"
        )
        examples = examples_from_scores(
            rows, inventory, [scores(values, prototype)], "legacy-v1"
        )
        calibration = [
            e
            for e, r in zip(examples, rows)
            if r["split"] == "calibration"
            and r["target"] is not None
            and r["stage"] not in {"repeat", "conflict"}
        ]
        fitted = fit_regularized_calibrator(
            calibration,
            ["lexical", "score", "unknown"],
            [],
            "cycle4-fresh-authored-clues",
            0.1,
            feature_schema="legacy-v1",
        )
        fitted.fit_metadata["representation"] = digest(
            [encoder.contract.space.space_id, kind, digest(inventory)]
        )
        result["methods"][kind] = replay(rows, examples, fitted, kind)
        result["methods"][kind]["calibration"] = record(fitted)
        result["methods"][kind]["encoding_seconds"] = sum(times)
        if kind == "clue":
            result["methods"]["automatic"] = replay(rows, examples, fitted, "automatic")
    result["correction_gain"] = (
        result["methods"]["clue"]["stages"]["correction"]["accuracy"]
        - result["methods"]["snapshot"]["stages"]["correction"]["accuracy"]
    )
    result["limitations"] = [
        "Authored eight-expression diagnostic with four held-out expressions; no natural conversation benchmark.",
        "The neutral conditioning word is shared evidence; clues are conservatively pooled in one correlation group.",
        "Negation/modality annotations remain metadata; no calibrated automatic scope or source-reliability model.",
        "Corrections use gold retraction in the clue arm; automatic coreference abstains on unresolved alternatives.",
    ]
    save(root / f"incremental-{model}.json", result)
    print(
        json.dumps(
            dict(
                model=model,
                correction_gain=result["correction_gain"],
                replay_drift=result["methods"]["clue"]["replay_drift"],
            )
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-4")
    p.add_argument("--model", type=int, required=True)
    args = p.parse_args()
    run(args.root, args.model)
