"""Preregistered first-loss audit; fixed expected spans are never resolver inputs."""

import json
import argparse
from pathlib import Path
from perception.contracts import Message
from perception.registration_lattice import RegistrationLattice, source_version
from perception.atomspace import identity
from .cycle4_corpus import save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", action="store_true")
    args = parser.parse_args()
    root = Path(
        ".semantic/cycle-18/diagnostic-5-inventory-stage"
        if args.inventory
        else ".semantic/cycle-18/diagnostic-1-candidate-stage"
    )
    root.mkdir(exist_ok=False)
    lock = json.loads(
        Path("docs/semantic-perception/cycle-17-fixture-lock.json").read_text()
    )
    cases = [
        c
        for phase in ["development", "variants"]
        for c in lock[phase]
        if c["name"].endswith("original-withdrawal")
    ]
    if args.inventory:
        new = json.loads(
            Path("docs/semantic-perception/cycle-18-fixture-lock.json").read_text()
        )
        cases = [c for c in new["development"] if c["name"] == "dev-inventory"]
    save(root / "expectations-before-execution.json", cases)
    lattice = RegistrationLattice("high-recall", budget=512)
    records = []
    for case in cases:
        row = case["messages"][1 if args.inventory else 0]
        message = Message(
            row["id"],
            "fixture",
            row["source"],
            row["timestamp"],
            row["text"],
            row["context"],
            row["provenance"],
        )
        extracted = lattice.extract(message)
        doc, registered = extracted[:2]
        by_span = {tuple(tuple(s) for s in r["components"]): r for r in registered}
        tokens = []
        for token in doc:
            if token.pos_ not in {"PROPN", "NOUN"} and token.ent_type_ != "PERSON":
                continue
            span = (token.idx, token.idx + len(token.text))
            r = by_span.get((span,))
            subject = token.dep_ in {"nsubj", "nsubjpass"} or (
                token.dep_ == "conj" and token.head.dep_ in {"nsubj", "nsubjpass"}
            )
            compatible = token.ent_type_ == "PERSON" or token.pos_ == "PROPN"
            chain, t, seen = [], token, set()
            for _ in range(32):
                chain.append(dict(index=t.i, text=t.text, dep=t.dep_, head=t.head.i))
                if t.i in seen or t.dep_ != "conj":
                    break
                seen.add(t.i)
                t = t.head
            tokens.append(
                dict(
                    span=list(span),
                    surface=token.text,
                    occurrence=identity(
                        "occurrence-v12", source_version(message), [list(span)]
                    ),
                    registered=r is not None,
                    registered_head=r["head"] if r else None,
                    token=token.i,
                    head=token.head.i,
                    head_surface=token.head.text,
                    head_dependency=token.head.dep_,
                    pos=token.pos_,
                    ner=token.ent_type_,
                    dependency=token.dep_,
                    subject_v17=subject,
                    compatible=compatible,
                    quoted=message.content[: token.idx].count('"') % 2 == 1,
                    eligible_v17=bool(r and subject and compatible),
                    first_loss="registration"
                    if not r
                    else "compatible_classification"
                    if not compatible
                    else "subject_membership"
                    if not subject
                    else None,
                    ancestry=chain,
                    source_version=source_version(message),
                )
            )
        records.append(
            dict(
                case=case["name"],
                tokens=tokens,
                registration_count=len(registered),
                expected=case["messages"][2 if args.inventory else 1]["alternatives"],
            )
        )
    save(
        root / "results.json",
        dict(
            status="COMPLETED",
            records=records,
            inference="Pinned parser only; no encoder forward or learned-score change",
        ),
    )
    print(
        json.dumps(
            {
                r["case"]: [
                    (t["surface"], t["first_loss"], len(t["ancestry"]))
                    for t in r["tokens"]
                ]
                for r in records
            }
        )
    )


if __name__ == "__main__":
    main()
