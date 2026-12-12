"""Fresh BGE inference, lazy pooling equivalence and matched isolated controls."""

import argparse
import json
from pathlib import Path
import numpy as np
from perception.atom_lattice import LatticeExtractor, occurrence
from perception.atomspace import AtomSpace
from perception.context_relations import RelationScorer, features
from perception.late_chunking import ContextEncoder
from perception.lazy_encoder import LazyContextEncoder
from perception.lazy_grounding import LazyPipeline
from perception.registration_lattice import RegistrationLattice
from perception.scheduling import Budget
from .cycle4_corpus import save
from .cycle9_neural import cosine
from .cycle10_relations import load, targets
from .cycle13_common import ROOT, cohort, interval, message


def controls(enc, output, runtime):
    texts = [
        "My Jaguar waited beside the garage.",
        "My Jaguar waited beside the jungle.",
        "Beside the garage, my Jaguar waited.",
        "Beside the jungle, my Jaguar waited.",
    ]
    vectors = []
    receipts = []
    for i, text in enumerate(texts):
        m = message(dict(id="control" + str(i), text=text))
        a = text.index("Jaguar")
        values, cost = enc.encode(text, [occurrence(m, [[a, a + 6]])])
        vectors.append(values["mean-prefix"][0])
        receipts.append(cost)
    ids = enc.tokenizer(texts[0], add_special_tokens=True)["input_ids"]
    solo = enc.forward([ids])[0]
    right = enc.forward([ids], pad_to=len(ids) + 12)[0]
    left = enc.forward([ids], left_padding=True, pad_to=len(ids) + 12)[0]
    padding = max(
        float(np.max(np.abs(solo - right))), float(np.max(np.abs(solo - left)))
    )
    special = {}
    for name, text in [
        ("unicode", "Zoë’s red Jaguar waited at Café Élan; e\u0301choes followed."),
        ("long", ("The engine waited beside the old garage. " * 90).strip()),
    ]:
        m = message(dict(id=name, text=text))
        parts = (
            [[0, 3], [text.index("Café"), text.index("Café") + 4]]
            if name == "unicode"
            else [[0, len(text)]]
        )
        _, special[name] = enc.encode(text, [occurrence(m, parts)])
    m = message(dict(id="native-lazy-views", text="Alice repaired the engine."))
    with AtomSpace(output / "native", runtime) as s:
        p = LazyPipeline(s, RegistrationLattice(), encoder=enc)
        p.register(m, Budget(120, 0))
        before = s.atoms("View")
        ticket = p.prepare_operation(m, p.work(m.message_id)[0], Budget(120, 1))
        p.publish(ticket, Budget(120, 1))
        assert not before and len(s.atoms("View")) == 3 and not s.atoms("Assertion")
        native = dict(
            views=s.atoms("View"), detail=ticket["detail"], state=p.state(m.message_id)
        )
    from perception.joint_grounding import JointPipeline

    with AtomSpace(output / "native-selection", runtime) as space:
        joint = JointPipeline(
            space,
            RegistrationLattice("high-recall", 512),
            encoder=enc,
            selector="greedy",
            predicate_model=ROOT / "relation-fits/linear.npz",
            selected_budget=64,
            selection_model=ROOT / "selector-fits/context-0.npz",
        )
        joint.register(m, Budget(120, 0))
        ticket = joint.prepare_operation(
            m, joint.select_work(m, joint.work(m.message_id), 0), Budget(120, 1)
        )
        joint.publish(ticket, Budget(120, 1))
        assert (
            joint.selection(m.message_id)[0]
            and space.atoms("View")
            and not space.atoms("Support")
        )
        native["joint_selection"] = dict(
            choices=joint.selection(m.message_id),
            views=len(space.atoms("View")),
            detail=ticket["detail"],
        )
        before_calls = enc.forward_calls
        enc.contexts.clear()
        joint.vectors.clear()
        work = joint.select_work(m, joint.work(m.message_id), 1)
        ticket = joint.prepare_operation(m, work, Budget(120, 1))
        joint.publish(ticket, Budget(120, 1))
        assert enc.forward_calls == before_calls
        native["native_view_reuse_without_context_forward"] = True
        joint.run(m, Budget(120, 2000))
        alternatives = [
            a for a in space.atoms("Proposal") if a[2] == "PREDICATE_ALTERNATIVES"
        ]
        assert alternatives and all(
            a[5] == "UNCALIBRATED_NOT_SUPPORT" for a in alternatives
        )
        native["predicate_alternatives"] = alternatives
        native["predicate_source_context_forwards"] = enc.forward_calls - before_calls
    matrix = np.vstack(vectors).astype(np.float64)
    q, _ = np.linalg.qr(np.random.default_rng(12).normal(size=(1024, 1024)))
    drift = float(np.max(np.abs(matrix @ matrix.T - (matrix @ q) @ (matrix @ q).T)))
    assert padding <= 1e-5 and drift <= 1e-10
    return dict(
        suffix_cosine=cosine(*vectors[:2]),
        prefix_cosine=cosine(*vectors[2:]),
        padding_max_abs=padding,
        orthogonal_gram_drift=drift,
        special=special,
        receipts=receipts,
        native=native,
        alignment="No new maps: Cycle 11 incompatible/failed transfer results remain historical diagnostics; representation contract unchanged",
    )


def run(output, split, cache, runtime, limit, verification):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    enc = LazyContextEncoder(
        ".semantic/cycle-4/models/1", output / "views", ROOT, verification=verification
    )
    control = controls(enc, output, runtime)
    save(output / "controls.json", control)
    reference = ContextEncoder(
        ".semantic/cycle-4/models/1",
        output / "reference",
        ROOT,
        verification=verification,
    )
    reference.model, reference.tokenizer = enc.model, enc.tokenizer
    scorer = RelationScorer.load(ROOT / "relation-fits/linear.npz")
    ex = LatticeExtractor()
    records = []
    failures = []
    for i, row in enumerate(cohort(split)[:limit]):
        header = json.loads((Path(cache) / f"{i}.json").read_text())
        if header["failure"]:
            failures.append(dict(id=row["id"], failure=header["failure"]))
            continue
        record, vectors, doc = load(i, row, cache, ex)
        spec = record["specs"]["gold"]
        required = {r["id"] for r in spec["rows"]} | {
            key for pair in spec["lookup"] for key in pair if key
        }
        spans = [r for r in record["rows"] if r["id"] in required]
        enc.contexts.clear()  # Explicit cache-disabled source forward in a fresh process.
        contextual, cc = enc.encode(row["text"], spans)
        key, hit = enc.prepare(row["text"])
        first, pc1 = enc.pool(key, spans[: len(spans) // 2])
        second, pc2 = enc.pool(key, spans[len(spans) // 2 :])
        lazy_drift = float(
            np.max(
                np.abs(
                    np.concatenate([first["mean-prefix"], second["mean-prefix"]])
                    - contextual["mean-prefix"]
                )
            )
        )
        reference_drift = None
        if i == 0:
            ref, refcost = reference.encode(row["text"], spans)
            reference_drift = max(
                float(np.max(np.abs(ref[k] - contextual[k]))) for k in ref
            )
            assert reference_drift <= 1e-10
        isolated, ic = enc.isolated(spans, batch_size=1)
        batched, bc = enc.isolated(spans, batch_size=8)
        cv = {r["id"]: v for r, v in zip(spans, contextual["mean-prefix"])}
        iv = {r["id"]: v for r, v in zip(spans, isolated)}
        cp = scorer.predict(features(spec["rows"], spec["pairs"], spec["lookup"], cv))
        ip = scorer.predict(features(spec["rows"], spec["pairs"], spec["lookup"], iv))
        cached_predictions = scorer.predict(
            features(spec["rows"], spec["pairs"], spec["lookup"], vectors)
        )
        score_drift = max(
            (abs(a[1] - b[1]) for a, b in zip(cp, cached_predictions)), default=0.0
        )
        assert score_drift <= 1e-10 and [p[0] for p in cp] == [
            p[0] for p in cached_predictions
        ]
        labels, _, _ = targets(spec, row["labels"], True)
        eligible = [k for k, label in enumerate(labels) if label]
        drift = max(
            float(np.max(np.abs(cv[r["id"]] - vectors[r["id"]]))) for r in spans
        )
        assert drift <= 1e-10 and lazy_drift <= 1e-10 and hit["forward_calls"] == 0
        value = dict(
            id=row["id"],
            source=row["source"],
            spans=len(spans),
            contextual=cc,
            isolated=ic,
            batched=bc,
            lazy_pooling=[pc1, pc2],
            cache_disabled_drift=drift,
            raw_score_drift=score_drift,
            lazy_pooling_drift=lazy_drift,
            reference_drift=reference_drift,
            isolated_batch_drift=float(np.max(np.abs(isolated - batched))),
            annotated_pairs=len(eligible),
            contextual_correct=sum(cp[k][0] in labels[k] for k in eligible),
            isolated_correct=sum(ip[k][0] in labels[k] for k in eligible),
        )
        records.append(value)
        save(output / f"{i}.json", value)
        print(json.dumps(dict(completed=i + 1, split=split)), flush=True)
    save(
        output / "results.json",
        dict(
            split=split,
            records=records,
            failed_inputs=failures,
            controls=control,
            quality_scope="Fixed contextual-trained linear scorer on annotated positive gold endpoint pairs; isolated representations not retrained; no graph equivalence claim",
            quality_contrast=interval(
                [
                    (r["contextual_correct"] - r["isolated_correct"])
                    / max(1, r["annotated_pairs"])
                    for r in records
                ]
            ),
            total_forwards=enc.forward_calls + reference.forward_calls,
            total_tokens=enc.tokens + reference.tokens,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--split", choices=["development", "final"], required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--limit", type=int, default=24)
    p.add_argument("--verification", action="store_true")
    p.add_argument("--runtime", default="/tmp/iter-cycle5-petta-clean-akvg6w11")
    a = p.parse_args()
    run(a.output, a.split, a.cache, a.runtime, a.limit, a.verification)
