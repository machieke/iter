"""FP32 diagnostic parity and FP64 full-width invariants on untouched development."""

import argparse
import json

import numpy as np

from perception.representations import unit

from .cycle4_corpus import save
from .cycle7_alignment import spectrum
from .cycle7_evaluate import Evaluation


def run(root):
    e = Evaluation(root)
    root = e.root
    lock = json.loads((root / "alignment-selection.json").read_text())
    development = json.loads((root / "map-development-metrics.json").read_text())
    ids = [i for i, r in enumerate(e.rows) if r["split"] == "development"]
    report = dict(
        scope="Fresh development FP32/64 arithmetic diagnostic; FP64 remains primary; encoder caches FP32 in both arms",
        cells={},
        invariants={},
        conditioning={},
        fp32_primary_eligible=False,
    )
    cells = {f"native-{m}": (e.vectors[m][ids], e.vectors[m][e.n :]) for m in range(3)}
    for direction, choice in lock["directions"].items():
        cell = development[choice["selected"]["cells"][0]]
        entry = lock["maps"][cell["map"]]
        q, p, _ = e.mapping_vectors(entry, "development", cell["view"])
        cells[direction + "/" + cell["view"]] = (q, p)
    for model in range(3):
        spec = spectrum(root, model, 5000, 0)
        for alpha in (0, 0.25, 0.5, 0.75, 1):
            for epsilon in (1e-6, 1e-4, 1e-2):
                operator = spec.operator(alpha, epsilon)
                gains = np.linalg.eigvalsh(operator)
                report["conditioning"][f"{model}/{alpha}/{epsilon}"] = dict(
                    finite=bool(np.isfinite(operator).all()),
                    operator_condition_number=float(gains[-1] / gains[0]),
                    maximum_absolute_amplification=float(gains[-1]),
                    isotropic_input_noise_energy_multiplier=float(np.mean(gains**2)),
                    alpha_zero_identity_max_error=(
                        float(np.max(abs(operator - np.eye(len(gains)))))
                        if alpha == 0
                        else None
                    ),
                    scope="Training covariance operator; algebraic noise amplification, not observed semantic error",
                )
    for name, (q, p) in cells.items():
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
        posterior = lambda s: np.exp((s - s.max(1, keepdims=True)) / 0.1) / np.exp(
            (s - s.max(1, keepdims=True)) / 0.1
        ).sum(1, keepdims=True)
        error = float(np.max(abs(posterior(s64) - posterior(s32))))
        maximum = float(np.max(abs(s64 - s32)))
        full_equal = bool(np.array_equal(order64, order32))
        sorted_scores = np.take_along_axis(s64, order64, axis=1)
        report["cells"][name] = dict(
            rows=len(ids),
            global_top20_rows_equal=int(
                np.sum(np.all(order64[:, :20] == order32[:, :20], axis=1))
            ),
            full_global_order_rows_equal=int(
                np.sum(np.all(order64 == order32, axis=1))
            ),
            best_candidate_agreement=float(np.mean(order64[:, 0] == order32[:, 0])),
            maximum_cosine_error=maximum,
            maximum_softmax_posterior_error=error,
            near_adjacent_ties_1e_6=int(
                np.sum(np.diff(-sorted_scores, axis=1) <= 1e-6)
            ),
            strict_development_parity=(
                "PASS" if full_equal and error <= 1e-6 else "FAIL"
            ),
            final_primary_eligibility="INELIGIBLE: only development parity audited; all primary transforms and scores use FP64",
        )
    registry = json.loads((root / "readout-registry.json").read_text())
    for name, entry in registry.items():
        if (
            entry["status"] != "COMPLETED"
            or entry["identity"]["kind"] == "linear"
            or entry["identity"]["kind"].startswith("native-classifier")
        ):
            continue
        model = entry["identity"]["model"]
        a = np.load(entry["path"])["linear"]
        q = e.vectors[model][ids[:16]]
        p = e.vectors[model][e.n :]
        error = float(np.max(abs(unit(q @ a) @ unit(p @ a).T - unit(q) @ unit(p).T)))
        if error > 1e-10:
            raise ValueError("Common full-width orthogonal rotation changed cosine")
        report["invariants"][name] = dict(
            maximum_full_score_error=error, threshold=1e-10, status="PASS"
        )
    save(root / "numerical-results.json", report)
    save("docs/semantic-perception/cycle-7-numerical-results.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-7")
    a = p.parse_args()
    run(a.root)
