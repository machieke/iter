"""Actual local PeTTa/PLN inference and an explicitly authored conversion domain.

This verifies runtime semantics, retraction, alternatives and conversion plumbing.
It does not calibrate natural-language truth or establish automatic grounding.
"""

import argparse
import json
import re
import subprocess
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from perception.contracts import UNKNOWN, digest
from perception.evidence import EvidenceLedger, EvidencePacket
from perception.memory import WorkingMemory
from perception.pln import TruthConversion, TruthValue

from .cycle4_corpus import save


def calibration():
    # Independent authored Bernoulli observations exercise the conversion API.
    # These synthetic labels are NOT evidence of real-world calibration quality.
    rng = np.random.default_rng(42)
    strength = np.linspace(0.05, 0.95, 240)
    labels = rng.random(len(strength)) < strength
    train = np.arange(160)
    # Interleave ranges so calibration is not merely strength extrapolation.
    permutation = rng.permutation(len(strength))
    train, test = permutation[train], permutation[160:]
    x = np.column_stack([strength[train], np.ones(len(train))])
    w = np.zeros(2)
    for _ in range(60):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        g = x.T @ (p - labels[train]) + 0.01 * w
        h = (x.T * (p * (1 - p))) @ x + 0.01 * np.eye(2)
        step = np.linalg.solve(h, g)
        w -= step
        if np.max(abs(step)) < 1e-8:
            break
    prior = float(labels[train].mean())
    intercept_lr = float(w[1] - np.log(prior / (1 - prior)))
    conversion = TruthConversion(
        "cycle4-authored-pln:"
        + digest([strength[train].tolist(), labels[train].tolist()]),
        "authored-compatibility",
        float(w[0]),
        intercept_lr,
        digest(train.tolist()),
    )
    pred = 1 / (1 + np.exp(-(strength[test] * w[0] + w[1])))
    return conversion, dict(
        domain="authored Bernoulli strength diagnostic only",
        training=len(train),
        held_out=len(test),
        held_out_brier=float(np.mean((pred - labels[test]) ** 2)),
        natural_language_calibrated=False,
        confidence_is_separate=True,
    )


def run(root, petta):
    root, petta = Path(root), Path(petta).resolve()
    library = petta / "lib" / "lib_pln.metta"
    if not library.is_file() or not (petta / "run.sh").is_file():
        save(
            root / "pln-results.json",
            dict(
                status="BLOCKED",
                reason="Existing local PeTTa/PLN checkout absent",
                path=str(petta),
            ),
        )
        return
    if any(c.isspace() or c in '()"' for c in str(library)):
        raise ValueError("PeTTa library path must be a safe atom")
    program = f"""!(import! &self {str(library)[:-6]})
(= (kb)
 ((Sentence ((Cue ref river) (stv 0.9 0.8)) (1))
  (Sentence ((Implication (Cue ref river) (Compatible ref riverbank)) (stv 0.95 0.9)) (2))
  (Sentence ((Implication (Cue ref cash) (Compatible ref finance)) (stv 0.95 0.9)) (3))))
(= (withdrawn)
 ((Sentence ((Implication (Cue ref river) (Compatible ref riverbank)) (stv 0.95 0.9)) (2))
  (Sentence ((Implication (Cue ref cash) (Compatible ref finance)) (stv 0.95 0.9)) (3))))
(= (corrected)
 ((Sentence ((Cue ref cash) (stv 0.95 0.9)) (4))
  (Sentence ((Implication (Cue ref river) (Compatible ref riverbank)) (stv 0.95 0.9)) (2))
  (Sentence ((Implication (Cue ref cash) (Compatible ref finance)) (stv 0.95 0.9)) (3))))
!(println! (cycle4-result before (PLN.Query (kb) (Compatible ref riverbank) 8 20 20)))
!(println! (cycle4-result alternative (PLN.Query (kb) (Compatible ref finance) 8 20 20)))
!(println! (cycle4-result withdrawn (PLN.Query (withdrawn) (Compatible ref riverbank) 8 20 20)))
!(println! (cycle4-result corrected (PLN.Query (corrected) (Compatible ref finance) 8 20 20)))
"""
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="cycle4-pln-") as temporary:
        path = Path(temporary) / "query.metta"
        path.write_text(program)
        completed = subprocess.run(
            ["bash", str(petta / "run.sh"), str(path)],
            cwd=petta,
            capture_output=True,
            text=True,
            timeout=30,
        )
    if completed.returncode:
        raise RuntimeError("Actual PeTTa inference failed: " + completed.stderr[-1000:])
    lines = [
        line
        for line in completed.stdout.splitlines()
        if line.startswith("(cycle4-result")
    ]
    matches = {
        label: (float(s), float(c))
        for label, s, c in re.findall(
            r"\(cycle4-result (\w+) \(\(stv ([\d.eE+-]+) ([\d.eE+-]+)\)",
            "\n".join(lines),
        )
    }
    if (
        set(matches) != {"before", "corrected"}
        or not any("withdrawn ()" in line for line in lines)
        or not any("alternative ()" in line for line in lines)
    ):
        raise AssertionError(
            "Unexpected PeTTa relational inference/retraction behavior"
        )
    conversion, fit_report = calibration()
    memory = WorkingMemory()
    ledger = EvidenceLedger(memory, [conversion.calibration_id])
    candidates = ["riverbank", "finance"]

    def packet(label, concept, retracts=()):
        truth = TruthValue(*matches[label])
        likelihoods = {c: 1.0 for c in candidates + [UNKNOWN]}
        likelihoods[concept] = conversion.likelihood_ratio(
            truth, "authored-compatibility"
        )
        return EvidencePacket(
            "ref",
            ["pln:" + label],
            "authored-graph",
            "2026-12-01T00:00:00Z",
            likelihoods,
            conversion.calibration_id,
            "pln-graph",
            likelihood_confidence=truth.confidence,
            kind="relational",
            coreference_hypotheses=[
                dict(candidate=c, unresolved=True) for c in candidates
            ],
            scope=dict(
                domain="authored-compatibility",
                pln_strength=truth.strength,
                pln_confidence=truth.confidence,
            ),
            retracts=list(retracts),
        )

    first = packet("before", "riverbank")
    ledger.apply(first, candidates)
    initial = {h.candidate_concept_id: h.probability for h in memory.hypotheses["ref"]}
    corrected = packet("corrected", "finance", [first.packet_id])
    ledger.apply(corrected, candidates)
    final = {h.candidate_concept_id: h.probability for h in memory.hypotheses["ref"]}
    ledger.apply(first, candidates)
    replay = {h.candidate_concept_id: h.probability for h in memory.hypotheses["ref"]}
    report = dict(
        status="EXECUTED",
        runtime="PeTTa PLN.Query",
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=petta, text=True
        ).strip(),
        dirty=bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=petta, text=True
            ).strip()
        ),
        program_hash=digest(program),
        results=lines,
        truth_values=matches,
        seconds=time.monotonic() - start,
        conversion=asdict(conversion),
        calibration=fit_report,
        initial_posterior=initial,
        corrected_posterior=final,
        retracted_packet_count=len(ledger.retired),
        replay_drift=max(abs(final[k] - replay[k]) for k in final),
        posterior_is_pln_truth=False,
        automatic_language_grounding=False,
        graph_retraction="Rebuild explicit graph without withdrawn premises, then execute real inference again",
    )
    save(root / "pln-results.json", report)
    print(
        json.dumps(
            {k: report[k] for k in ("status", "results", "seconds", "replay_drift")}
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-4")
    p.add_argument("--petta", required=True)
    args = p.parse_args()
    run(args.root, args.petta)
