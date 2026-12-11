"""Cache-disabled context controls, matched isolated costs and native relation attachment."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from perception.atom_lattice import LatticeExtractor
from perception.atom_pipeline import seed_atoms
from perception.atomspace import AtomSpace
from perception.composition import (
    CompositionalPipeline as ContextPipeline,
    event_frames,
)
from perception.atom_lattice import occurrence
from perception.event_relations import event_features, WIDTHS
from perception.context_relations import RelationScorer
from perception.independent_encoder import IndependentEncoder
from perception.late_chunking import ContextEncoder
from perception.event_relation_encoder import EventRelationEncoder as RelationEncoder
from perception.scheduling import Budget
from .cycle4_corpus import save
from .cycle8_corpus import sha
from .cycle11_common import interval
from .cycle9_neural import controls, cosine
from .cycle11_common import ROOT, cohort, message
from .cycle10_relations import load, targets


def run(output, split, cache, runtime, verification=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    encoder = ContextEncoder(
        ".semantic/cycle-4/models/1", output / "views", ROOT, verification=verification
    )
    control = controls(encoder, output, runtime)
    # The imported control's old alignment status is historical; Cycle 11 fits are separate.
    control["alignment"] = "See independently fitted Cycle 11 exact-contract cells"
    save(output / "controls.json", control)
    independent = IndependentEncoder(
        ".semantic/cycle-4/models/2",
        output / "independent-views",
        ROOT,
        verification=verification,
    )
    independent_output = output / "independent-controls"
    independent_output.mkdir()
    independent_control = controls(independent, independent_output, runtime)
    independent_control["alignment"] = "See Cycle 11 exact-contract cells"
    save(independent_output / "controls.json", independent_control)
    selection_path = Path("docs/semantic-perception/cycle-11-selection.json")
    selection = (
        json.loads(selection_path.read_text())
        if selection_path.exists()
        else {"relation_model": "frozen-linear", "relation_features": "frozen"}
    )
    if not selection_path.exists() and split != "development":
        raise ValueError("Final neural checks require committed selection")
    model = RelationScorer.load(
        ROOT / "relation-fits" / (selection["relation_model"] + ".npz")
    )
    extractor = LatticeExtractor()
    records = []
    failed_inputs = []
    for i, row in enumerate(cohort(split)[:24]):
        if verification and records:
            break
        header = json.loads((Path(cache) / f"{i}.json").read_text())
        if header.get("failure"):
            failed_inputs.append(dict(id=row["id"], failure=header["failure"]))
            continue
        record, vectors, doc = load(i, row, cache, extractor)
        spec = record["specs"]["gold"]
        required = {r["id"] for r in spec["rows"]} | {
            key for pair in spec["lookup"] for key in pair if key
        }
        if selection["relation_features"] == "trigger":
            for frame in event_frames(doc)[0]:
                t = doc[frame["trigger"]]
                required.add(
                    occurrence(message(row), [[t.idx, t.idx + len(t.text)]])["id"]
                )
        spans = [r for r in record["rows"] if r["id"] in required]
        contextual, cost_context = encoder.encode(row["text"], spans)
        isolated, cost_isolated = encoder.isolated(spans, batch_size=1)
        batched, cost_batched = encoder.isolated(spans, batch_size=8)
        cv = {r["id"]: v for r, v in zip(spans, contextual["mean-prefix"])}
        iv = {r["id"]: v for r, v in zip(spans, isolated)}
        cx = event_features(message(row), doc, spec, cv, selection["relation_features"])
        ix = event_features(message(row), doc, spec, iv, selection["relation_features"])
        cp = model.predict(cx)
        ip = model.predict(ix)
        labels, _, _ = targets(spec, row["labels"], True)
        eligible = [k for k, label in enumerate(labels) if label]
        drift = max(
            float(np.max(np.abs(cv[r["id"]] - vectors[r["id"]]))) for r in spans
        )
        receipt = dict(
            id=row["id"],
            spans=len(spans),
            contextual=cost_context,
            isolated=cost_isolated,
            batched=cost_batched,
            isolated_batch_drift=float(np.max(np.abs(isolated - batched))),
            cache_disabled_drift=drift,
            mean_isolated_context_cosine=float(
                np.mean(
                    [cosine(a, b) for a, b in zip(contextual["mean-prefix"], isolated)]
                )
            ),
            annotated_pairs=len(eligible),
            contextual_correct=sum(cp[k][0] in labels[k] for k in eligible),
            isolated_correct=sum(ip[k][0] in labels[k] for k in eligible),
            quality_scope="Frozen contextual scorer, annotated-positive predicate top1; not full semantic equivalence",
        )
        assert drift <= 1e-6
        records.append(receipt)
        save(output / (str(i) + ".json"), receipt)
        print(json.dumps(dict(completed=i + 1, split=split)), flush=True)
    # New optional encoder path actually attaches candidates to the native store.
    scorer_path = ROOT / "relation-fits" / (selection["relation_model"] + ".npz")
    manifest = output / "scorer-manifest.json"
    save(
        manifest,
        dict(
            encoder_contract=asdict(encoder.contracts["mean-prefix"]),
            sha256=sha(scorer_path),
            feature_width=WIDTHS[selection["relation_features"]],
            feature_kind=selection["relation_features"],
        ),
    )
    relation_encoder = RelationEncoder(
        ".semantic/cycle-4/models/1",
        output / "relation-views",
        ROOT,
        relation_scorer=scorer_path,
        relation_manifest=manifest,
        verification=verification,
    )
    # Reuse loaded model assets in-process, but execute a new forward for this fixture.
    relation_encoder.model, relation_encoder.tokenizer = (
        encoder.model,
        encoder.tokenizer,
    )
    fixture = message(
        dict(id="native-relations", text="Alice owns a car. The car is near London.")
    )
    with AtomSpace(output / "relation-atoms", runtime) as space:
        space.apply("seed", seed_atoms())
        p = ContextPipeline(space, encoder=relation_encoder)
        stages = p.run(fixture, Budget(120, 5))
        candidates = [
            a for a in space.atoms("Proposal") if a[2] == "RELATION_CANDIDATE"
        ]
        assert candidates and any(a[5] == "UNRESOLVED_ALTERNATIVE" for a in candidates)
        support = space.atoms("Support")
        assert not any(a[5] == "RELATION_CANDIDATE" for a in support)
        native = dict(
            stages=stages,
            candidates=candidates,
            stats=space.stats(),
            new_forwards=relation_encoder.forward_calls,
        )
    summary = dict(
        verification=verification,
        split=split,
        records=records,
        failed_inputs=failed_inputs,
        quality_status="BLOCKED_MISSING_INPUT"
        if failed_inputs
        else "COMPLETE_MATCHED_COHORT",
        controls=control,
        independent_controls=independent_control,
        native_relation_attachment=native,
        quality_contrast=interval(
            [
                (r["contextual_correct"] - r["isolated_correct"])
                / max(1, r["annotated_pairs"])
                for r in records
            ]
        ),
        total_forwards=encoder.forward_calls
        + independent.forward_calls
        + relation_encoder.forward_calls,
        total_tokens=encoder.tokens + independent.tokens + relation_encoder.tokens,
    )
    save(output / "results.json", summary)
    print(
        json.dumps(
            dict(
                status="PASS",
                documents=len(records),
                forwards=summary["total_forwards"],
                tokens=summary["total_tokens"],
            )
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--split", choices=["development", "final"], required=True)
    p.add_argument("--verification", action="store_true")
    p.add_argument("--runtime", default="/tmp/iter-cycle5-petta-clean-akvg6w11")
    a = p.parse_args()
    run(a.output, a.split, a.cache, a.runtime, a.verification)
