"""Direct cache-disabled one-query student versus three-encoder teacher latency."""

import json
import time
from pathlib import Path

import numpy as np

from perception.contracts import digest
from perception.representations import unit

from .cycle4_corpus import save
from .cycle5_visibility import make_encoder
from .cycle7_extract import MODES
from .cycle7_metrics import paired
from .cycle8_benchmark import exact_top
from .cycle8_data import Evaluation, gate, read
from .cycle8_evaluate import vectors
from .cycle8_resources import check_lease
from .cycle8_router import route
from .cycle8_student import fuse


def run(root=".semantic/cycle-8"):
    root = Path(root)
    path = root / "student-live-cost.json"
    if path.exists():
        raise ValueError("Preserve prior direct inference attempts")
    evaluation = Evaluation(root)
    selection = read("retrieval-selection", root)
    registry = read("method-registry", root)
    router = read("encoder-router-selection", root)
    ids = sorted(
        (i for i, r in enumerate(evaluation.rows) if r["split"] == "development"),
        key=lambda i: digest(["cycle8-live-cost", evaluation.rows[i]["id"]]),
    )[:32]
    if len(ids) != 32:
        raise ValueError("Complete fixed direct inference cohort unavailable")
    rows = [evaluation.rows[i] for i in ids]
    methods = {
        "teacher": "fusion-0-1-2",
        **{f"student-{m}": selection["students"][str(m)]["cells"][0] for m in range(3)},
        **{f"native-{m}": f"native-{m}" for m in range(3)},
    }
    encoder = {}
    startup = {}
    for model in range(3):
        started = time.perf_counter()
        deadline, lease = check_lease(root, verification=True)
        instance = make_encoder(
            ".semantic/cycle-4", model, MODES[model], threads=2, batch_size=1
        )
        instance.backend.inference_deadline = deadline
        instance.backend.heartbeat = lease
        instance.backend.early_exit = model == 1
        if instance.cache_entries != 0:
            raise ValueError("Fresh inference forbids result-cache reuse")
        instance.encode_records([evaluation.data.rows[ids[0]]], role="query")
        encoder[model] = instance
        startup[str(model)] = time.perf_counter() - started
    prototypes, adapters, index_costs = {}, {}, {}
    for name, key in methods.items():
        started = time.perf_counter()
        case = registry[key]
        _, p, _, _, valid = vectors(evaluation, case, "development")
        if not valid.all():
            raise ValueError("Incomplete exact live prototype index")
        prototypes[name] = unit(p)
        if name.startswith("student-"):
            data = np.load(case["entry"]["path"])
            adapters[name] = {k: data[k] for k in data.files}
        index_costs[name] = dict(
            seconds=time.perf_counter() - started,
            bytes=int(prototypes[name].nbytes),
            prototype_encoders=(
                3
                if name == "teacher"
                or (
                    name.startswith("student-")
                    and case["identity"].get("kind") != "native-supervised"
                )
                else 1
            ),
        )
    scales = read("teacher-training", root)["scales"]
    methods["encoder-router"] = "pre-encoder-native-router"
    timings = {name: np.zeros((3, len(ids))) for name in methods}
    components = {name: [] for name in methods}
    errors = {m: 0.0 for m in range(3)}
    parity = {name: 0 for name in methods}
    for seed in range(3):
        rng = np.random.default_rng(seed)
        for i, row_id in enumerate(ids):
            order = list(methods)
            rng.shuffle(order)
            for name in order:
                check_lease(root, verification=True)
                started = time.perf_counter()
                routed_model = (
                    int(route([rows[i]], router)[0])
                    if name == "encoder-router"
                    else None
                )
                index_name = (
                    f"native-{routed_model}" if routed_model is not None else name
                )
                models = (
                    list(range(3))
                    if name == "teacher"
                    else [
                        (
                            routed_model
                            if routed_model is not None
                            else int(name.rsplit("-", 1)[1])
                        )
                    ]
                )
                encoded = []
                for model in models:
                    before = encoder[model].forward_passes
                    vector = (
                        encoder[model]
                        .encode_records([evaluation.data.rows[row_id]], role="query")[0]
                        .astype(float)
                    )
                    if encoder[model].forward_passes <= before:
                        raise ValueError("Fresh query did not execute a model forward")
                    encoded.append(vector)
                t1 = time.perf_counter()
                if name == "teacher":
                    q = fuse(encoded, scales)
                elif name.startswith("student-"):
                    q = (
                        unit(encoded[0]) @ adapters[name]["linear"]
                        + adapters[name]["offset"]
                    )
                else:
                    q = encoded[0]
                q = unit(q)
                t2 = time.perf_counter()
                top = exact_top(q @ prototypes[index_name].T)[0]
                t3 = time.perf_counter()
                timings[name][seed, i] = t3 - started
                components[name].append(
                    dict(
                        encode=t1 - started,
                        transform=t2 - t1,
                        retrieval=t3 - t2,
                        encoder_passes=len(models),
                    )
                )
                # Verification and cache comparisons occur outside timed dispatch.
                for model, vector in zip(models, encoded):
                    errors[model] = max(
                        errors[model],
                        float(
                            np.max(
                                abs(
                                    vector
                                    - evaluation.vectors[model][row_id : row_id + 1]
                                )
                            )
                        ),
                    )
                cached = [evaluation.vectors[m][row_id : row_id + 1] for m in models]
                if name == "teacher":
                    reference = fuse(cached, scales)
                elif name.startswith("student-"):
                    reference = (
                        unit(cached[0]) @ adapters[name]["linear"]
                        + adapters[name]["offset"]
                    )
                else:
                    reference = cached[0]
                expected = exact_top(unit(reference) @ prototypes[index_name].T)[0]
                parity[name] += int(np.array_equal(top, expected))
            if (i + 1) % 8 == 0:
                print(json.dumps(dict(seed=seed, queries=i + 1)), flush=True)
    verification = {}
    for model in range(3):
        proto_ids = sorted(
            range(evaluation.n, len(evaluation.data.items)),
            key=lambda i: digest(evaluation.data.items[i]["id"]),
        )[:4]
        check_lease(root, verification=True)
        fresh = encoder[model].encode_records(
            [evaluation.data.items[i] for i in proto_ids], role="document"
        )[0]
        error = float(np.max(abs(fresh - evaluation.vectors[model][proto_ids])))
        verification[str(model)] = dict(
            query_maximum_absolute_error=errors[model],
            prototype_maximum_absolute_error=error,
            tolerance=1e-4,
            status="PASS" if max(errors[model], error) <= 1e-4 else "FAIL",
            forward_calls=encoder[model].forward_passes,
            result_cache_entries=encoder[model].cache_entries,
            prototype_ids_hash=digest(
                [evaluation.data.items[i]["id"] for i in proto_ids]
            ),
        )
    result = dict(
        rows=len(ids),
        query_ids=[evaluation.data.rows[i]["id"] for i in ids],
        seeds=[0, 1, 2],
        methods={},
        startup_seconds=startup,
        index=index_costs,
        fresh_inference=verification,
        scope="Direct serial encoding + adapter + exact search, randomized method order per query; all three models resident to avoid repeated load bias; startup and offline indexes separate; warm steady-state latency only",
        precision="FP32 native inference / FP64 adapter and exact retrieval",
        threads=2,
        dependencies_and_weights_reused=True,
        result_cache_reused=False,
        teacher_at_student_inference=False,
    )
    mean = {name: t.mean(0) for name, t in timings.items()}
    for name in methods:
        saving = (
            paired(
                1 - mean[name] / mean["teacher"], np.zeros(len(rows)), rows, family=3
            )
            if name != "teacher"
            else None
        )
        point = 1 - float(mean[name].sum() / mean["teacher"].sum())
        result["methods"][name] = dict(
            method=methods[name],
            mean_seconds=float(mean[name].mean()),
            latency_quantiles=np.quantile(timings[name], [0.5, 0.95, 0.99]).tolist(),
            saving=point,
            paired_relative_saving=saving,
            component_mean={
                k: float(np.mean([v[k] for v in components[name]]))
                for k in ("encode", "transform", "retrieval")
            },
            query_encoder_passes=3 if name == "teacher" else 1,
            cached_top20_parity_rows=parity[name],
            comparisons=len(rows) * 3,
            cost_gate=(
                ("PASS" if point >= 0.25 and gate(saving, 0.25, False) else "FAIL")
                if name.startswith("student-")
                else "REFERENCE"
            ),
        )
    router_cost = result["methods"]["encoder-router"]["mean_seconds"]
    native_cost = result["methods"][f"native-{router['strongest_native']}"][
        "mean_seconds"
    ]
    result["methods"]["encoder-router"].update(
        actual_relative_cost_to_strongest_native=router_cost / native_cost,
        actual_cost_parity_within_one_percent=abs(router_cost / native_cost - 1)
        <= 0.01,
        actual_cost_within_reference_budget=router_cost <= native_cost,
        cost_gate="REFERENCE",
    )
    np.savez(root / "student-live-costs.npz", **timings)
    save(path, result)
    save("docs/semantic-perception/cycle-8-student-live-cost.json", result)
    if any(v["status"] != "PASS" for v in verification.values()):
        raise ValueError("Fresh inference numerical parity failed; receipts retained")


if __name__ == "__main__":
    run()
