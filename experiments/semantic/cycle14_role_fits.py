"""Fixed supervised attachment domain, matched syntax/context ridge comparisons."""

import argparse
import json
from pathlib import Path
import numpy as np
from perception.registration_lattice import RegistrationLattice
from perception.lazy_encoder import LazyContextEncoder
from perception.role_evidence import token_rows, candidates, features, RoleScorer
from .cycle14_common import ROOT, cohort, message
from .cycle4_corpus import save
from .cycle8_corpus import sha


def encode(split, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    ex = RegistrationLattice("high-recall", 512)
    enc = LazyContextEncoder(
        ".semantic/cycle-4/models/1", ROOT / "role-views", ROOT, verification=True
    )
    xx = []
    ys = []
    groups = []
    records = []
    for i, row in enumerate(cohort(split, dataset="role")):
        msg = message(row)
        doc, registered, _, _ = ex.extract(msg)
        vectors, cost = enc.encode(row["text"], token_rows(doc))
        values = vectors["mean-prefix"]
        np.savez_compressed(output / f"{i}.npz", tokens=values)
        pairs = []
        labels = []
        loss = []
        for event in row["labels"]["events"]:
            span = doc.char_span(*event["trigger"], alignment_mode="strict")
            if span is None or len(span) != 1:
                loss.append(
                    dict(stage="trigger_token_projection", span=event["trigger"])
                )
                continue
            ti = span.root.i
            admitted = candidates(doc, registered, ti)
            gold = {tuple(a["head"]): set() for a in event["arguments"]}
            for a in event["arguments"]:
                gold[tuple(a["head"])].add(a["role"])
            for h in admitted:
                pairs.append((ti, h))
                labels.append(
                    sorted(gold.get((doc[h].idx, doc[h].idx + len(doc[h].text)), set()))
                )
            admitted_spans = {
                (doc[h].idx, doc[h].idx + len(doc[h].text)) for h in admitted
            }
            loss.extend(
                dict(stage="argument_admission", span=list(head), roles=sorted(role))
                for head, role in gold.items()
                if head not in admitted_spans
            )
        x = features(doc, pairs, values, True)
        xx.extend(x)
        ys.extend(labels)
        groups.extend([row["source"]] * len(x))
        record = dict(
            id=row["id"],
            source=row["source"],
            pairs=pairs,
            labels=labels,
            loss=loss,
            cost=cost,
            array_sha256=sha(output / f"{i}.npz"),
        )
        save(output / f"{i}.json", record)
        records.append(record)
        if i % 16 == 0:
            print(
                json.dumps(
                    dict(split=split, completed=i + 1, forwards=enc.forward_calls)
                ),
                flush=True,
            )
    np.savez_compressed(output / "features.npz", x=np.asarray(xx).reshape(-1, 188))
    save(output / "labels.json", dict(labels=ys, groups=groups))
    save(
        output / "summary.json",
        dict(
            split=split,
            documents=len(records),
            examples=len(ys),
            forwards=enc.forward_calls,
            tokens=enc.tokens,
            records=records,
            scope="Only annotated UP predicate domains supply attachment negatives; no absent-trigger or relation-existence negatives",
        ),
    )


def train(cache, output):
    cache, output = Path(cache), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    with np.load(cache / "features.npz") as data:
        x = data["x"]
    lab = json.loads((cache / "labels.json").read_text())
    fits = {}
    for contextual in [False, True]:
        for regularization in [1, 10, 100]:
            for seed in [0, 1, 2]:
                name = (
                    f"{'context' if contextual else 'syntax'}-{regularization}-{seed}"
                )
                model = RoleScorer.fit(
                    x if contextual else x[:, :60],
                    lab["labels"],
                    lab["groups"],
                    contextual,
                    regularization,
                    seed,
                )
                path = output / (name + ".npz")
                model.save(path)
                fits[name] = dict(
                    path=str(path),
                    sha256=sha(path),
                    contract=model.contract,
                    features=len(model.mean),
                    classes=model.classes,
                    seed=seed,
                    regularization=regularization,
                    contextual=contextual,
                )
    save(
        output / "fits.json",
        dict(
            fits=fits,
            training_examples=len(x),
            groups=len(set(lab["groups"])),
            primary_seed=0,
            stability_seeds=[1, 2],
        ),
    )
    print(json.dumps(dict(fits=len(fits), examples=len(x))))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split")
    p.add_argument("--cache")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    train(a.cache, a.output) if a.cache else encode(a.split, a.output)
