"""Fresh-development FP32 parity plus symbolic identity across multi-view retrieval."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from perception.concept_memory import ConceptMemory, SQLiteBackend, ViewContract
from perception.representations import unit

from .cycle4_corpus import save
from .cycle6_corpus import sha
from .cycle8_data import Evaluation, read
from .cycle8_evaluate import vectors


def numerical(root):
    root = Path(root)
    e = Evaluation(root)
    registry = read("method-registry", root)
    lock = read("retrieval-selection", root)
    names = lock["calibration_methods"]
    report = dict(
        cells={},
        primary_precision="float64",
        encoder_precision="Frozen FP32 contracts",
        scope="Fresh development only; no tolerance relaxation",
        full_order_required=True,
        posterior_tolerance=1e-6,
    )
    for name in names:
        q, p, ids, _, _ = vectors(e, registry[name], "development")
        map_diagnostic = None
        if registry[name]["category"] in {"metric", "student", "frozen"}:
            if registry[name]["category"] == "frozen":
                from .cycle7_alignment import matrices

                linear = matrices(root, registry[name]["entry"])[0]
            else:
                linear = np.load(registry[name]["entry"]["path"])["linear"]
            singular = np.linalg.svd(linear, compute_uv=False)
            map_diagnostic = dict(
                shape=list(linear.shape),
                rank=int(np.sum(singular > singular[0] * 1e-10)),
                singular_min=float(singular[-1]),
                singular_max=float(singular[0]),
                condition=(
                    float(singular[0] / singular[-1]) if singular[-1] > 0 else None
                ),
            )
        s64 = unit(q) @ unit(p).T
        q32, p32 = q.astype("float32"), p.astype("float32")
        q32 /= np.maximum(
            np.linalg.norm(q32, axis=1, keepdims=True), np.finfo("float32").tiny
        )
        p32 /= np.maximum(
            np.linalg.norm(p32, axis=1, keepdims=True), np.finfo("float32").tiny
        )
        s32 = q32 @ p32.T
        order64 = np.argsort(-s64, axis=1, kind="stable")
        order32 = np.argsort(-s32, axis=1, kind="stable")

        def posterior(s):
            v = np.exp((s - s.max(1, keepdims=True)) / 0.1)
            return v / v.sum(1, keepdims=True)

        error = float(np.max(abs(posterior(s64) - posterior(s32))))
        report["cells"][name] = dict(
            map_diagnostic=map_diagnostic,
            rows=len(ids),
            maximum_score_error=float(np.max(abs(s64 - s32))),
            maximum_posterior_error=error,
            full_order_equal=int(np.sum(np.all(order64 == order32, axis=1))),
            top20_equal=int(np.sum(np.all(order64[:, :20] == order32[:, :20], axis=1))),
            decision_agreement=float(np.mean(order64[:, 0] == order32[:, 0])),
            strict_gate=(
                "PASS" if np.array_equal(order64, order32) and error <= 1e-6 else "FAIL"
            ),
        )
    save(root / "numerical-checks.json", report)
    save("docs/semantic-perception/cycle-8-numerical-checks.json", report)


def memory(root):
    root = Path(root)
    e = Evaluation(root)
    directory = root / "concept-memory-demo"
    directory.mkdir(exist_ok=True)
    path = directory / "registry.sqlite3"
    if path.exists():
        raise ValueError("Preserve prior memory demonstration")
    store = ConceptMemory(SQLiteBackend(path))
    contracts = {}
    for m, c in e.caches.items():
        i = c.identity["contract"]
        contracts[m] = ViewContract(
            i["model_id"],
            i["revision"],
            str(i["layer"]),
            i["pooling"],
            c.identity["access"]["carrier_version"],
            i["normalization"],
            1024,
            i["precision"],
        )
    registry = read("method-registry", root)
    case = registry["metric-0-1-0-diagonal"]
    arrays = np.load(case["entry"]["path"])
    target = replace(
        contracts[1], transform_id="cycle8:metric-0-1-0-diagonal", precision="float64"
    )
    store.register_transform(
        target.transform_id, contracts[0], target, case["entry"]["sha256"]
    )
    ids = list(range(min(32, len(e.data.inventory))))
    for j in ids:
        p = e.data.inventory[j]
        store.register_existing(
            p["id"],
            p["aliases"],
            [p["definition"]],
            dict(source="FEWS dictionary", external_id=p["id"]),
        )
        originals = {
            m: store.put_view(
                p["id"],
                f"native-{m}",
                contracts[m],
                e.vectors[m][e.n + j],
                dict(input_id=p["id"], space=e.caches[m].identity["space_id"]),
            )
            for m in range(3)
        }
        value = (e.vectors[0][e.n + j] @ arrays["linear"] + arrays["offset"]) @ arrays[
            "factor"
        ]
        store.put_view(
            p["id"],
            "transferred",
            target,
            value,
            dict(
                map=case["entry"]["sha256"],
                role="source-native document transferred to conditioned target geometry",
            ),
            parent=originals[0],
        )
    before = store.snapshot()
    serialized = store.export()
    restored = ConceptMemory(SQLiteBackend(directory / "restarted.sqlite3"))
    restored.restore(serialized)
    assert restored.export() == serialized
    native_ids = [
        store.get_view(e.data.inventory[j]["id"], "native-0")["concept_id"] for j in ids
    ]
    transferred_ids = [
        store.get_view(e.data.inventory[j]["id"], "transferred")["concept_id"]
        for j in ids
    ]
    assert native_ids == transferred_ids
    query = next(i for i, r in enumerate(e.rows) if r["split"] == "development")
    native = np.array([store.get_view(c, "native-0")["vector"] for c in native_ids])
    transferred = np.array(
        [store.get_view(c, "transferred")["vector"] for c in transferred_ids]
    )
    mapped = (
        e.vectors[0][query : query + 1] @ arrays["linear"] + arrays["offset"]
    ) @ arrays["factor"]
    scores = dict(
        native=(unit(e.vectors[0][query : query + 1]) @ unit(native).T)[0],
        transferred=(unit(mapped) @ unit(transferred).T)[0],
    )
    result = dict(
        status="PASS",
        concepts=len(ids),
        native_views=3 * len(ids),
        derived_views=len(ids),
        identity_is_vector_hash=False,
        deterministic_restart=True,
        source_query=e.rows[query]["id"],
        retrieval={
            name: [native_ids[j] for j in np.argsort(-values, kind="stable")[:5]]
            for name, values in scores.items()
        },
        same_symbolic_ids=native_ids == transferred_ids,
        geometric_equivalence_claimed=False,
        snapshot_head=before["head"],
        originals_immutable=True,
        automatic_concepts_created=0,
        explicit_existing_dictionary_imports=len(ids),
        enabled_by_default=False,
        contract_tests="tests/test_semantic_cycle8.py",
        persistent_database_sha256=sha(path),
    )
    save(root / "memory-contract-results.json", result)
    save("docs/semantic-perception/cycle-8-multi-view-contracts.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["numerical", "memory"])
    p.add_argument("--root", default=".semantic/cycle-8")
    a = p.parse_args()
    {"numerical": numerical, "memory": memory}[a.stage](a.root)
