"""Calibrate on held-out calibration documents, lock development choices, then score.

Run `calibrate`, commit calibration-lock.json, and only then run `evaluate`.
All target prototypes are independent definitions or training-only examples.
"""

import argparse
import hashlib
import json
import time
from collections import Counter, OrderedDict, defaultdict

import numpy as np

from perception.contracts import UNKNOWN, digest

from .cycle3_corpus import bucket
from .cycle3_metrics import binary_metrics
from .cycle4 import PAIRS, scores, vectors
from .cycle4_corpus import load, save
from .cycle4_fit import Data
from .cycle4_metrics import (
    balanced_weights,
    fit_calibration,
    interval,
    mask_for,
    open_features,
    probabilities,
    probability_summary,
    rank_rows,
    ranked_summary,
    summary,
)


class Scorer:
    def __init__(self, root):
        self.data = Data(root)
        self.root = self.data.root
        self.methods = dict(self.data.registry)
        for m in self.data.meta:
            self.methods[f"native-{m}"] = dict(
                kind="native",
                source=m,
                target=m,
                source_query_passes=1,
                target_query_passes=0,
            )
            self.methods[f"native-training-{m}"] = dict(
                kind="native",
                source=m,
                target=m,
                prototypes="training",
                source_query_passes=1,
                target_query_passes=0,
            )
            if len(self.data.meta[m]["views"]) > 1:
                self.methods[f"unprompted-output-{m}"] = dict(
                    kind="native",
                    source=m,
                    target=m,
                    view=1,
                    source_query_passes=1,
                    target_query_passes=0,
                    correctly_instructed=False,
                )
        self.methods["lexical-prior"] = dict(
            kind="lexical",
            source_query_passes=0,
            target_query_passes=0,
            supervision="50k training sense counts",
        )
        self.mrl_metadata = None
        if 3 in self.data.meta:
            if len(self.data.meta[3]["views"]) > 1:
                self.mrl_metadata = self.data.meta[3]
            elif (self.root / "high-final-output.json").exists():
                self.mrl_metadata = json.loads(
                    (self.root / "high-final-output.json").read_text()
                )
                if self.mrl_metadata["contracts"][0] != self.data.meta[3]["contracts"][
                    0
                ] or self.mrl_metadata["views"][1] != [
                    self.data.meta[3]["spec"]["layers"],
                    self.data.meta[3]["spec"]["pooling"],
                ]:
                    raise ValueError("Auxiliary high-width output contract mismatch")
        if self.mrl_metadata is not None:
            self.data.validate_cache_binding(self.mrl_metadata)
            self.mrl_array = np.load(self.mrl_metadata["array"], mmap_mode="r")
            for dimension in (64, 128, 256, 512, 768, 1024, 1536, 2048, 2560):
                self.methods[f"unprompted-final-MRL-3-{dimension}"] = dict(
                    kind="native_mrl",
                    source=3,
                    target=3,
                    view=1,
                    dimension=dimension,
                    source_query_passes=1,
                    target_query_passes=0,
                    correctly_instructed=False,
                    mrl_on_final_output=True,
                    output_cache={
                        k: self.mrl_metadata[k]
                        for k in ("array", "array_sha256", "cache_key")
                    },
                    open_set_calibrated=False,
                )
        self.methods["native-fusion"] = dict(
            kind="fusion",
            members=[f"native-{m}" for m in range(3)],
            source_query_passes=3,
            target_query_passes=0,
        )
        for a, b in PAIRS:
            parent = f"absolute-{a}-{b}-50000-0"
            if parent in self.methods:
                self.methods[parent + "-training"] = dict(
                    self.methods[parent], prototypes="training", parent=parent
                )
                self.methods[f"aligned-fusion-{a}-{b}"] = dict(
                    kind="fusion",
                    members=[f"native-{a}", parent],
                    source_query_passes=1,
                    target_query_passes=0,
                )
                self.methods[f"matched-native-fusion-{a}-{b}"] = dict(
                    kind="fusion",
                    members=[f"native-{a}", f"native-{b}"],
                    source_query_passes=2,
                    target_query_passes=0,
                )
        for name, method in list(self.methods.items()):
            if method["kind"] == "random":
                self.methods[
                    f"residual-random-{method['source']}-{method['target']}"
                ] = dict(
                    method,
                    kind="residual_random",
                    representation="residual",
                    reference="centroid",
                    subtraction="none",
                    offset_application="linear part only",
                )
            if method["kind"] in {"pca", "random_projection"}:
                self.methods[name + "-projected"] = dict(
                    method, kind="projected", parent=name
                )
                self.methods[name + "-native"] = dict(
                    method,
                    kind="native_projected",
                    target=method["source"],
                    parent=name,
                )
            if method["kind"] == "residual":
                a, b = method["source"], method["target"]
                absolute = f"absolute-{a}-{b}-50000-0"
                self.methods[name + "-absolute-map"] = dict(
                    method,
                    file=self.methods[absolute]["file"],
                    sha256=self.methods[absolute]["sha256"],
                    diagnostics=self.methods[absolute]["diagnostics"],
                    kind="residual_absolute_map",
                    parent=absolute,
                )
                self.methods[name + "-hybrid"] = dict(
                    kind="hybrid",
                    residual=name,
                    absolute=absolute,
                    source=a,
                    target=b,
                    source_query_passes=1,
                    target_query_passes=0,
                )
        for model in self.data.meta:
            for reference in ("centroid", "isolated", "neutral"):
                if not (self.root / "references" / f"{reference}-{model}.npz").exists():
                    continue
                for normalization in (
                    "none",
                    "before-subtraction",
                    "after-subtraction",
                ):
                    self.methods[
                        f"native-residual-{reference}-{normalization}-{model}"
                    ] = dict(
                        kind="native_residual",
                        source=model,
                        target=model,
                        reference=reference,
                        subtraction=normalization,
                        source_query_passes=1,
                        target_query_passes=0,
                    )
                self.methods[f"no-context-{reference}-{model}"] = dict(
                    kind="reference",
                    source=model,
                    target=model,
                    reference=reference,
                    source_query_passes=0,
                    target_query_passes=0,
                )
        # These paths use independently estimated maps. Canonical alignment is a
        # separate algebraically cycle-consistent control, not empirical evidence.
        for family in ("absolute", "residual", "displacement"):
            names = {
                (a, b): f"absolute-{a}-{b}-50000-0"
                if family == "absolute"
                else f"residual-centroid-none-{a}-{b}"
                if family == "residual"
                else f"displacement-{a}-{b}"
                for a, b in PAIRS
            }
            if not all(name in self.methods for name in names.values()):
                continue
            for a, b in PAIRS:
                c = next(m for m in range(3) if m not in (a, b))
                self.methods[f"path-{family}-{a}-{c}-{b}"] = dict(
                    kind="path",
                    source=a,
                    target=b,
                    family=family,
                    members=[names[a, c], names[c, b]],
                    source_query_passes=1,
                    target_query_passes=0,
                )
            for a in range(3):
                b, c = [m for m in range(3) if m != a]
                self.methods[f"cycle-{family}-{a}-{b}-{c}"] = dict(
                    kind="path",
                    source=a,
                    target=a,
                    family=family,
                    members=[names[a, b], names[b, c], names[c, a]],
                    source_query_passes=1,
                    target_query_passes=0,
                )
        if 3 in self.data.meta:
            high_n = max(
                (m["n"] for m in self.methods.values() if m["kind"] == "highwidth"),
                default=0,
            )
            for a, b in PAIRS:
                members = [f"highwidth-{a}-3-{high_n}-0", f"highwidth-3-{b}-{high_n}-0"]
                if all(n in self.methods for n in members):
                    self.methods[f"path-highwidth-{a}-3-{b}"] = dict(
                        kind="path",
                        source=a,
                        target=b,
                        family="absolute",
                        members=members,
                        n=high_n,
                        direct_comparison=f"absolute-{a}-{b}-{high_n}-0",
                        source_query_passes=1,
                        target_query_passes=0,
                    )
            for model in range(3):
                for a, b in ((3, model), (model, 3)):
                    members = [
                        f"highwidth-{a}-{b}-{high_n}-0",
                        f"highwidth-{b}-{a}-{high_n}-0",
                    ]
                    if all(n in self.methods for n in members):
                        self.methods[f"cycle-highwidth-{a}-{b}-{a}"] = dict(
                            kind="path",
                            source=a,
                            target=a,
                            family="absolute",
                            members=members,
                            n=high_n,
                            source_query_passes=1,
                            target_query_passes=0,
                            algebraic_pair_constraint="Reverse maps share paired data; low-width return can be identity by construction, high-width return loses rank",
                        )
        self.hybrids = {}
        inventory_id = "inventory:" + digest(self.data.inventory)
        hashes = {}

        def artifact_hash(path):
            path = str(path)
            if path not in hashes:
                with open(path, "rb") as handle:
                    hashes[path] = hashlib.file_digest(handle, "sha256").hexdigest()
            return hashes[path]

        for method in self.methods.values():
            method["inventory_id"] = inventory_id
            if method.get("output_cache"):
                cache = method["output_cache"]
                if artifact_hash(cache["array"]) != cache["array_sha256"]:
                    raise ValueError("Auxiliary final-output cache checksum mismatch")
            if method.get("file"):
                checksum = artifact_hash(method["file"])
                if method.get("sha256") and checksum != method["sha256"]:
                    raise ValueError("Fitted map checksum mismatch")
                method["sha256"] = checksum
            if method["kind"] in {"projected", "native_projected"}:
                method["projection_sha256"] = artifact_hash(
                    self.root / "maps" / (method["parent"] + "-projection.npz")
                )
            if method["kind"] == "lexical":
                method["counts_sha256"] = artifact_hash(
                    self.root / "references" / "lexical-counts.npy"
                )
            if method.get("family", method.get("representation")) == "displacement":
                method["functional_application"] = (
                    "Exploratory application of a context-transition linear map to centroid residuals; distinct from its typed displacement registry validation"
                )
            for role in ("source", "target"):
                model = method.get(role)
                if model is not None:
                    meta = (
                        self.mrl_metadata
                        if method["kind"] == "native_mrl"
                        else self.data.meta[model]
                    )
                    method[role + "_representation"] = dict(
                        contract=meta["contracts"][method.get("view", 0)],
                        cache_key=meta.get("cache_key"),
                        array_sha256=meta.get("array_sha256"),
                    )
                    reference = method.get("reference")
                    if not reference and method.get(
                        "family", method.get("representation")
                    ) in {"residual", "displacement"}:
                        reference = "centroid"
                    if reference:
                        method[role + "_reference_sha256"] = artifact_hash(
                            self.root / "references" / f"{reference}-{model}.npz"
                        )
                        if reference in {"isolated", "neutral"}:
                            method["reference_cost_policy"] = (
                                "Warm cached lexical references; a new source expression requires one additional source-only lexical reference encoding, not target-query encoding"
                            )
                            method[
                                "cold_source_reference_passes_per_unseen_expression"
                            ] = 1
                    if role == "target" and method.get("prototypes") == "training":
                        method["training_prototypes_sha256"] = artifact_hash(
                            self.root
                            / "references"
                            / f"training-prototypes-{model}.npy"
                        )
        for method in self.methods.values():
            members = list(method.get("members", [])) + [
                method[key]
                for key in ("parent", "absolute", "residual")
                if key in method
            ]
            if members:
                method["member_contract_hashes"] = {
                    name: digest(self.methods[name]) for name in members
                }
        lock = self.root / "calibration-lock.json"
        if lock.exists():
            self.hybrids = json.loads(lock.read_text())["hybrids"]
        self._score_cache = OrderedDict()
        self._score_bytes = 0

    def prediction(self, name, ids):
        key = (name, tuple(ids))
        if key in self._score_cache:
            self._score_cache.move_to_end(key)
            return self._score_cache[key]
        value = self._prediction(name, ids)
        self._score_cache[key] = value
        self._score_bytes += value.nbytes
        while self._score_bytes > 512 * 1024**2 and len(self._score_cache) > 1:
            _, old = self._score_cache.popitem(last=False)
            self._score_bytes -= old.nbytes
        return value

    def _prediction(self, name, ids):
        method = self.methods[name]
        kind = method["kind"]
        rows = [self.data.rows[i] for i in ids]
        if kind == "lexical":
            counts = np.load(self.root / "references" / "lexical-counts.npy")
            return np.broadcast_to(np.log1p(counts), (len(ids), len(counts))).copy()
        if kind == "fusion":
            return np.mean([self.prediction(n, ids) for n in method["members"]], axis=0)
        if kind == "hybrid":
            weight = self.hybrids[name]
            return (1 - weight) * self.prediction(
                method["absolute"], ids
            ) + weight * self.prediction(method["residual"], ids)
        a, b = method["source"], method["target"]
        if kind == "native_mrl":
            prototype_ids = np.arange(
                len(self.data.rows), len(self.data.rows) + len(self.data.inventory)
            )
            q = vectors(self.mrl_metadata, self.mrl_array, 1, ids)
            p = vectors(self.mrl_metadata, self.mrl_array, 1, prototype_ids)
            return scores(q[:, : method["dimension"]], p[:, : method["dimension"]])
        q = self.data.value(a, ids, method.get("view", 0))
        if kind == "supervised":
            fit = np.load(method["file"])
            return q @ fit["linear"] + fit["offset"]
        p = self.data.prototypes(b, method.get("view", 0))
        if method.get("prototypes") == "training":
            p = np.load(self.root / "references" / f"training-prototypes-{b}.npy")
        if kind in {"projected", "native_projected"}:
            projection = np.load(
                self.root / "maps" / (method["parent"] + "-projection.npz")
            )
            q = (q - projection["source_mean"]) @ projection["source"]
            if kind == "native_projected":
                p = (p - projection["source_mean"]) @ projection["source"]
            else:
                q = q @ projection["linear"] + projection["offset"]
                p = (p - projection["target_mean"]) @ projection["target"]
        elif kind == "native_residual":
            q = self.data.subtract(
                a, q, rows, method["reference"], method["subtraction"]
            )
            p = self.data.subtract(
                b, p, self.data.inventory, method["reference"], method["subtraction"]
            )
        elif kind == "reference":
            reference, fallback = self.data.reference(a, method["reference"])
            q = np.array([reference.get(r["expression"], fallback) for r in rows])
        elif kind == "path":
            family = method["family"]
            if family != "absolute":
                q = self.data.subtract(a, q, rows, "centroid", "none")
                p = self.data.subtract(b, p, self.data.inventory, "centroid", "none")
            for member in method["members"]:
                fit = np.load(self.methods[member]["file"])
                q = q @ fit["linear"] + (fit["offset"] if family == "absolute" else 0)
        elif kind != "native":
            fit = np.load(method["file"])
            if method.get("representation") in {"residual", "displacement"}:
                reference, normalization = (
                    method.get("reference", "centroid"),
                    method.get("subtraction", "none"),
                )
                q = self.data.subtract(a, q, rows, reference, normalization)
                p = self.data.subtract(
                    b, p, self.data.inventory, reference, normalization
                )
                q = q @ fit["linear"]
            else:
                q = q @ fit["linear"] + fit["offset"]
        return scores(q, p)


def decision_thresholds(p, rows, inventory, decision_eligible=None):
    lookup = {p["id"]: i for i, p in enumerate(inventory)}
    unknown = np.array([r["target"] == UNKNOWN for r in rows])
    best = None
    eligible = (
        np.ones(len(rows), bool)
        if decision_eligible is None
        else np.asarray(decision_eligible, bool)
    )
    # A finite, fixed grid is selected on development only.
    for t in np.linspace(0, 1, 101):
        selected = p[:, -1] >= t
        precision = unknown[selected].mean() if selected.any() else 0
        recall = selected[unknown].mean() if unknown.any() else 0
        if precision >= 0.8 and (best is None or recall > best[0]):
            best = (float(recall), float(t))
    ut = best[1] if best else 1.00001
    pred = p[:, :-1].argmax(1)
    correct = np.array(
        [
            pred[i]
            in {lookup[t] for t in r.get("targets", [r["target"]]) if t in lookup}
            for i, r in enumerate(rows)
        ]
    )
    confidence = p[np.arange(len(p)), pred]
    best = None
    for t in np.linspace(0, 1, 101):
        selected = (p[:, -1] < ut) & (confidence >= t) & eligible
        coverage = selected[~unknown].mean() if (~unknown).any() else 0
        error = (~correct[selected]).mean() if selected.any() else 1
        if error <= 0.05 and (best is None or coverage > best[0]):
            best = (float(coverage), float(t))
    return dict(
        unknown=ut,
        known=best[1] if best else 1.00001,
        development_unknown_gate_feasible=ut <= 1,
        development_known_risk_feasible=best is not None,
        grid="0:0.01:1; no feasible rule selects no commitments",
    )


def calibration_names(scorer):
    high_n = max(
        (m["n"] for m in scorer.methods.values() if m["kind"] == "highwidth"), default=0
    )
    return [
        name
        for name, m in scorer.methods.items()
        if m["kind"]
        in {
            "native",
            "fusion",
            "hybrid",
            "residual",
            "residual_absolute_map",
            "lexical",
            "supervised",
        }
        or (m["kind"] == "primary" and m["n"] == 50000 and m["seed"] == 0)
        or (m["kind"] == "highwidth" and m["n"] == high_n and m["seed"] == 0)
    ]


def simple_unknown_rules(scores, rows, inventory, gated):
    """Development thresholds on raw compatibility, without calling it probability."""
    x = open_features(scores, mask_for(rows, inventory, gated))
    unknown = np.array([r["target"] == UNKNOWN for r in rows])
    rules = {}
    for column, name in ((0, "maximum"), (1, "margin"), (2, "neighborhood-mean")):
        value = -x[:, column]
        thresholds = sorted(set(np.quantile(value, np.linspace(0, 1, 101)).tolist()))
        choices = []
        for threshold in thresholds:
            take = value >= threshold
            precision = unknown[take].mean() if take.any() else 0
            recall = take[unknown].mean() if unknown.any() else 0
            if precision >= 0.8:
                choices.append((float(recall), threshold))
        best = max(choices, default=None)
        rules[name] = dict(
            column=column,
            threshold=best[1] if best else None,
            development_recall=best[0] if best else 0,
            feasible=best is not None,
            score_direction="negative raw feature",
            probability=False,
        )
    return rules


def calibrate(root):
    scorer = Scorer(root)
    data = scorer.data
    dev = np.array([i for i in data.queries if data.rows[i]["split"] == "development"])
    cal = np.array([i for i in data.queries if data.rows[i]["split"] == "calibration"])
    dr = [data.rows[i] for i in dev]
    checkpoint = data.root / "calibration-attempts.json"
    report = (
        json.loads(checkpoint.read_text())
        if checkpoint.exists()
        else dict(
            methods={},
            hybrids={},
            selection_id=data.lock["selection_id"],
            final_labels_opened=False,
        )
    )
    input_hash = digest(
        [scorer.methods, [r for r in data.rows if r["split"] != "evaluation"]]
    )
    if report.get("input_hash", input_hash) != input_hash:
        raise ValueError(
            "Calibration inputs changed since checkpoint; preserve the old run"
        )
    report["input_hash"] = input_hash
    scorer.hybrids.update(report["hybrids"])
    for name, method in scorer.methods.items():
        if method["kind"] != "hybrid" or name in report["hybrids"]:
            continue
        absolute, residual = (
            scorer.prediction(method["absolute"], dev),
            scorer.prediction(method["residual"], dev),
        )
        choices = [
            (
                summary((1 - w) * absolute + w * residual, dr, data.inventory, True)[
                    "sense_balanced_accuracy"
                ],
                w,
            )
            for w in (0, 0.25, 0.5, 0.75, 1)
        ]
        weight = max(choices, key=lambda x: (x[0], -x[1]))[1]
        report["hybrids"][name] = scorer.hybrids[name] = weight
        save(checkpoint, report)
    for name in calibration_names(scorer):
        method = scorer.methods[name]
        method_cal = cal
        if 3 in (method.get("source"), method.get("target")):
            available = set(data.meta[3]["ids"])
            method_cal = np.array([i for i in cal if i in available])
        method_cr = [data.rows[i] for i in method_cal]
        for gated in (True, False):
            key = name + (":gated" if gated else ":ungated")
            start = time.monotonic()
            identity = "cycle4-method:" + digest(
                [
                    data.lock["selection_id"],
                    name,
                    scorer.methods[name],
                    gated,
                    report["hybrids"].get(name),
                ]
            )
            if key in report["methods"]:
                if report["methods"][key]["calibrator"]["identity"] != identity:
                    raise ValueError("Checkpoint calibration identity changed")
                continue
            fit = fit_calibration(
                scorer.prediction(name, method_cal),
                method_cr,
                data.inventory,
                gated,
                identity,
            )
            p = probabilities(
                scorer.prediction(name, dev), dr, data.inventory, fit, identity
            )
            thresholds = decision_thresholds(
                p, dr, data.inventory, np.any(scorer.prediction(name, dev) != 0, axis=1)
            )
            report["methods"][key] = dict(
                calibrator=fit,
                thresholds=thresholds,
                seconds=time.monotonic() - start,
                calibration_observations=len(method_cr),
                calibration_documents=len({r["document"] for r in method_cr}),
            )
            method = scorer.methods[name]
            if (
                method["kind"] in {"native", "lexical", "highwidth"}
                or method["kind"] == "primary"
            ):
                report["methods"][key]["simple_unknown_rules"] = simple_unknown_rules(
                    scorer.prediction(name, dev), dr, data.inventory, gated
                )
                report["methods"][key]["calibration_unknown_prior"] = sum(
                    r["target"] == UNKNOWN for r in method_cr
                ) / len(method_cr)
            save(checkpoint, report)
            print("Calibrated", key, flush=True)
    report["method_manifest_hash"] = digest(scorer.methods)
    report["calibration_lock_id"] = "cycle4-calibration-lock:" + digest(report)
    save(data.root / "calibration-lock.json", report)


def probability_intervals(
    p, rows, inventory, thresholds, repetitions=1000, decision_eligible=None
):
    lookup = {r["id"]: i for i, r in enumerate(inventory)}
    unknown = np.array([r["target"] == UNKNOWN for r in rows])
    pred = p[:, :-1].argmax(1)
    correct = np.array(
        [
            pred[i]
            in {lookup[t] for t in r.get("targets", [r["target"]]) if t in lookup}
            for i, r in enumerate(rows)
        ]
    )
    pu = p[:, -1] >= thresholds["unknown"]
    eligible = (
        np.ones(len(rows), bool)
        if decision_eligible is None
        else np.asarray(decision_eligible, bool)
    )
    accepted = (~pu) & (p[np.arange(len(p)), pred] >= thresholds["known"]) & eligible
    outputs = {}
    for group in ("document", "expression"):
        labels = sorted({r[group] for r in rows})
        groups = {
            label: np.array([i for i, r in enumerate(rows) if r[group] == label])
            for label in labels
        }

        def metric(ids):
            u, a, up, c = unknown[ids], accepted[ids], pu[ids], correct[ids]
            return [
                u[up].mean() if up.any() else np.nan,
                up[u].mean() if u.any() else np.nan,
                a[~u].mean() if (~u).any() else np.nan,
                (~c[a]).mean() if a.any() else np.nan,
            ]

        rng = np.random.default_rng(0)
        samples = np.array(
            [
                metric(
                    np.concatenate(
                        [
                            groups[labels[j]]
                            for j in rng.integers(len(labels), size=len(labels))
                        ]
                    )
                )
                for _ in range(repetitions)
            ]
        )
        result = {}
        for j, key in enumerate(
            (
                "unknown_precision",
                "unknown_recall",
                "known_commitment_coverage",
                "selective_error",
            )
        ):
            valid = samples[:, j][np.isfinite(samples[:, j])]
            result[key] = (
                dict(
                    low=float(np.quantile(valid, 0.025)),
                    high=float(np.quantile(valid, 0.975)),
                    valid_replicates=len(valid),
                )
                if len(valid)
                else None
            )
        outputs[group] = dict(
            repetitions=repetitions, groups=len(labels), metrics=result
        )
    return outputs


def evaluate(root):
    scorer = Scorer(root)
    data = scorer.data
    lock = json.loads((data.root / "calibration-lock.json").read_text())
    if lock["calibration_lock_id"] != "cycle4-calibration-lock:" + digest(
        {k: v for k, v in lock.items() if k != "calibration_lock_id"}
    ):
        raise ValueError("Calibration lock content integrity mismatch")
    if lock["method_manifest_hash"] != digest(scorer.methods):
        raise ValueError("Method manifest changed after calibration lock")
    # The only final-label read in the primary experiment happens after locks.
    final_rows, _ = load(root, final=True)
    ids = np.array([i for i in data.queries if data.rows[i]["split"] == "evaluation"])
    rows = [final_rows[i] for i in ids]
    training_expressions = {data.rows[i]["expression"] for i in data.train}
    training_senses = Counter(data.rows[i]["target"] for i in data.order(0)[:50000])

    def unknown_kind(row):
        if row["target"] != UNKNOWN:
            return "known"
        if bucket(row["expression"], 37) == 0:
            return "withheld-expression"
        if any(bucket(s, 7) == 0 for s in row.get("senses", [])):
            return "withheld-sense"
        if row["expression"] not in training_expressions:
            return "unseen-expression"
        return "outside-selected-inventory"

    strata = defaultdict(list)
    for i, row in enumerate(rows):
        strata[unknown_kind(row)].append(i)
    tracks = {
        "all": np.arange(len(ids)),
        "source_disjoint": np.array(
            [
                i
                for i, r in enumerate(rows)
                if r["source"] in {"semeval2013", "semeval2015"}
            ]
        ),
    }
    if not len(tracks["source_disjoint"]):
        raise ValueError("Strict source track is empty; check source contract")
    path = data.root / "results.json"
    report = (
        json.loads(path.read_text())
        if path.exists()
        else dict(
            methods={},
            comparisons={},
            calibration_lock_id=lock["calibration_lock_id"],
            selection_id=data.lock["selection_id"],
            tracks={k: len(v) for k, v in tracks.items()},
        )
    )
    report["reference_coverage"] = {}
    report["task_contract"] = dict(
        query_spans="Provided corpus annotations; not an end-to-end span-extraction evaluation",
        alias_gate="Uses the corpus expression/lemma, not an independently inferred runtime lemma",
        rare_sense_subgroup="At most five occurrences in the 50k seed-0 alignment sample, fixed across methods",
        unseen_expression_subgroup="Absent from the union of all three primary training samples; not a per-method or pretraining novelty claim",
        highwidth_exposure="Bounded 5k high-width training has less exposure than the shared primary-corpus subgroup definition",
    )
    if report["calibration_lock_id"] != lock["calibration_lock_id"]:
        raise ValueError("Result checkpoint belongs to a different calibration lock")
    for model in data.meta:
        for reference in ("centroid", "isolated", "neutral"):
            if not (data.root / "references" / f"{reference}-{model}.npz").exists():
                continue
            mapping, _ = data.reference(model, reference)
            report["reference_coverage"][f"{model}:{reference}"] = dict(
                final={
                    track: dict(
                        observations=len(subset),
                        fallback=sum(
                            rows[i]["expression"] not in mapping for i in subset
                        ),
                    )
                    for track, subset in tracks.items()
                },
                inventory_fallback=sum(
                    p["expression"] not in mapping for p in data.inventory
                ),
                fallback_policy="global training mean for unseen training-centroid expressions",
            )
    rank_dir = data.root / "ranks"
    rank_dir.mkdir(exist_ok=True)
    for name, method in scorer.methods.items():
        if name in report["methods"]:
            continue
        start = time.monotonic()
        value = scorer.prediction(name, ids)
        gated, ungated = (
            rank_rows(value, rows, data.inventory, True),
            rank_rows(value, rows, data.inventory, False),
        )

        def summarize_subset(subset, ranked):
            return ranked_summary(
                {k: v[subset] for k, v in ranked.items()}, [rows[i] for i in subset]
            )

        metrics = {}
        for track, subset in tracks.items():
            rr, ss = [rows[i] for i in subset], value[subset]
            metrics[track] = {
                "gated": summarize_subset(subset, gated),
                "ungated": summarize_subset(subset, ungated),
            }
            for use_gate in (True, False):
                key = name + (":gated" if use_gate else ":ungated")
                if key in lock["methods"]:
                    entry = lock["methods"][key]
                    calibrator, thresholds = entry["calibrator"], entry["thresholds"]
                    expected_identity = "cycle4-method:" + digest(
                        [
                            data.lock["selection_id"],
                            name,
                            method,
                            use_gate,
                            lock["hybrids"].get(name),
                        ]
                    )
                    if calibrator["identity"] != expected_identity:
                        raise ValueError(
                            "Final scorer does not match the calibrated method"
                        )
                    p = probabilities(
                        ss, rr, data.inventory, calibrator, calibrator["identity"]
                    )
                    branch = metrics[track]["gated" if use_gate else "ungated"]
                    branch["open_set"] = probability_summary(
                        p,
                        rr,
                        data.inventory,
                        thresholds["known"],
                        thresholds["unknown"],
                        decision_eligible=np.any(ss != 0, axis=1),
                    )
                    branch["fixed_08"] = probability_summary(
                        p,
                        rr,
                        data.inventory,
                        0.8,
                        decision_eligible=np.any(ss != 0, axis=1),
                    )
                    if "simple_unknown_rules" in entry:
                        features = open_features(
                            ss, mask_for(rr, data.inventory, use_gate)
                        )
                        unknown = np.array([r["target"] == UNKNOWN for r in rr])
                        branch["simple_unknown_baselines"] = {}
                        for label, rule in entry["simple_unknown_rules"].items():
                            raw = -features[:, rule["column"]]
                            take = (
                                raw >= rule["threshold"]
                                if rule["threshold"] is not None
                                else np.zeros(len(rr), bool)
                            )
                            branch["simple_unknown_baselines"][label] = dict(
                                precision=float(unknown[take].mean())
                                if take.any()
                                else None,
                                recall=float(take[unknown].mean())
                                if unknown.any()
                                else None,
                                known_false_rejection=float(take[~unknown].mean())
                                if (~unknown).any()
                                else None,
                                threshold=rule["threshold"],
                                probability=False,
                                discrimination=binary_metrics(raw, unknown),
                            )
                        prior = entry["calibration_unknown_prior"]
                        branch["simple_unknown_baselines"][
                            "constant-calibration-prior"
                        ] = dict(
                            probability=prior,
                            brier=float(np.mean((prior - unknown) ** 2)),
                            nll=float(
                                np.mean(
                                    -np.log(
                                        np.where(unknown, prior, 1 - prior).clip(1e-300)
                                    )
                                )
                            ),
                        )
                    if (
                        track == "source_disjoint"
                        and use_gate
                        and (
                            name.startswith("native-")
                            or method["kind"] in {"primary", "highwidth"}
                        )
                    ):
                        branch["open_set_intervals"] = probability_intervals(
                            p,
                            rr,
                            data.inventory,
                            thresholds,
                            decision_eligible=np.any(ss != 0, axis=1),
                        )
                        balanced, _ = balanced_weights(
                            rr, np.array([r["target"] != UNKNOWN for r in rr])
                        )
                        ambiguous = np.flatnonzero(balanced)
                        if len(ambiguous):
                            branch["ambiguous_known_commitments"] = probability_summary(
                                p[ambiguous],
                                [rr[i] for i in ambiguous],
                                data.inventory,
                                thresholds["known"],
                                thresholds["unknown"],
                                decision_eligible=np.any(ss[ambiguous] != 0, axis=1),
                            )
                    if use_gate and (
                        method["kind"] in {"native", "lexical", "highwidth"}
                        or method["kind"] == "primary"
                        and method["n"] == 50000
                        and method["seed"] == 0
                    ):
                        branch["unknown_strata"] = {}
                        for label in sorted(strata):
                            select = np.array(
                                [
                                    j
                                    for j, row in enumerate(rr)
                                    if unknown_kind(row) == label
                                ]
                            )
                            if len(select):
                                branch["unknown_strata"][label] = probability_summary(
                                    p[select],
                                    [rr[j] for j in select],
                                    data.inventory,
                                    thresholds["known"],
                                    thresholds["unknown"],
                                    decision_eligible=np.any(ss[select] != 0, axis=1),
                                )
        np.savez(
            rank_dir / (name + ".npz"),
            correct=gated["correct"],
            mrr=ungated["mrr"],
            best=gated["best"],
            known=gated["known"],
        )
        if method["kind"] in {
            "native",
            "primary",
            "residual",
            "hybrid",
            "supervised",
            "lexical",
            "highwidth",
        }:
            metrics["subgroups"] = {}
            for field in ("source", "pos"):
                for label in sorted({str(r.get(field, "missing")) for r in rows}):
                    select = np.array(
                        [
                            i
                            for i, r in enumerate(rows)
                            if str(r.get(field, "missing")) == label
                        ]
                    )
                    metrics["subgroups"][field + ":" + label] = summarize_subset(
                        select, gated
                    )
            for label, select in (
                (
                    "multiword",
                    [i for i, r in enumerate(rows) if " " in r["expression"]],
                ),
                (
                    "rare-known-sense-training-count-at-most-5",
                    [
                        i
                        for i, r in enumerate(rows)
                        if r["target"] != UNKNOWN and training_senses[r["target"]] <= 5
                    ],
                ),
                (
                    "unseen-training-expression",
                    [
                        i
                        for i, r in enumerate(rows)
                        if r["expression"] not in training_expressions
                    ],
                ),
            ):
                if select:
                    metrics["subgroups"][label] = summarize_subset(
                        np.array(select), gated
                    )
        report["methods"][name] = dict(
            method=method, metrics=metrics, score_seconds=time.monotonic() - start
        )
        save(path, report)
        print(
            "Scored",
            name,
            metrics["source_disjoint"]["gated"]["sense_balanced_accuracy"],
            flush=True,
        )
    comparisons = []
    for a, b in PAIRS:
        absolute = f"absolute-{a}-{b}-50000-0"
        if absolute not in scorer.methods:
            continue
        comparisons.append(
            (absolute, f"native-{b}", "mrr", "mean", "transfer_noninferiority")
        )
        for name, method in scorer.methods.items():
            if (
                method.get("source") == a
                and method.get("target") == b
                and method["kind"] in {"residual", "hybrid"}
            ):
                comparisons.append(
                    (
                        name,
                        absolute,
                        "correct",
                        "sense-balanced",
                        "residual_improvement",
                    )
                )
    for a, b, field, metric, gate in comparisons:
        key = a + ":" + b
        if key in report["comparisons"]:
            continue
        first, second = (
            np.load(rank_dir / (a + ".npz"))[field],
            np.load(rank_dir / (b + ".npz"))[field],
        )
        subset = tracks["source_disjoint"]
        report["comparisons"][key] = dict(
            gate=gate,
            intervals={
                group: interval(
                    first[subset],
                    second[subset],
                    [rows[i] for i in subset],
                    metric,
                    group,
                )
                for group in ("document", "expression")
            },
            multiplicity="family6 corrected primary centroid/raw residual; other residual ablations exploratory",
        )
        save(path, report)
    report["coverage"] = dict(
        sources=dict(Counter(r["source"] for r in rows)),
        expressions=len({r["expression"] for r in rows}),
        unknown=int(sum(r["target"] == UNKNOWN for r in rows)),
        pretraining_exposure="unknown",
        unknown_strata={key: len(value) for key, value in strata.items()},
        unknown_stratum_priority="withheld expression, then any withheld acceptable sense, then unseen expression, then outside selected inventory",
        tracks={
            track: dict(
                mentions=len(subset),
                documents=len({rows[i]["document"] for i in subset}),
                expressions=len({rows[i]["expression"] for i in subset}),
                multiword=sum(" " in rows[i]["expression"] for i in subset),
                unknown=sum(rows[i]["target"] == UNKNOWN for i in subset),
                unknown_strata=dict(Counter(unknown_kind(rows[i]) for i in subset)),
            )
            for track, subset in tracks.items()
        },
    )
    save(path, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["calibrate", "evaluate"])
    parser.add_argument("--root", default=".semantic/cycle-4")
    args = parser.parse_args()
    globals()[args.stage](args.root)
