"""Actual PeTTa retained belief-state withdrawal and re-inference versus rebuild."""

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from perception.contracts import digest

from .cycle4_corpus import save
from .cycle4_pln import calibration

REVISION = "ca3b4d81d4fdee74fae1c313a52a20ab7fff99c8"


def program(petta, cycles=32):
    lib = Path(petta) / "lib/lib_pln"
    if any(c.isspace() or c in '()"' for c in str(lib)):
        raise ValueError("Unsafe fixed library path")
    rules = """(Sentence ((Implication (Cue ref river) (Compatible ref riverbank)) (stv 0.95 0.9)) (2))
  (Sentence ((Implication (Compatible ref riverbank) (Conclusion ref riverbank)) (stv 0.9 0.9)) (3))
  (Sentence ((Implication (Cue ref cash) (Compatible ref finance)) (stv 0.95 0.9)) (4))
  (Sentence ((Implication (Compatible ref finance) (Conclusion ref finance)) (stv 0.9 0.9)) (5))"""
    lines = [
        f"!(import! &self {lib})",
        "(= (prune $beliefs $withdrawn) (collapse (let (Sentence $x $stamp) (superpose $beliefs) (if (StampDisjoint $stamp $withdrawn) (Sentence $x $stamp) (empty)))))",
        f"!(bind! belief-state (new-state ({rules})))",
    ]
    for i in range(cycles):
        cue, meaning = ("river", "riverbank") if i % 2 == 0 else ("cash", "finance")
        other = "finance" if meaning == "riverbank" else "riverbank"
        stamp = 100 + i
        strength = 0.9 if i % 2 == 0 else 0.95
        sentence = f"(Sentence ((Cue ref {cue}) (stv {strength} 0.8)) ({stamp}))"
        if i:
            lines += [
                f"!(change-state! belief-state (prune (get-state belief-state) ({stamp - 1})))",
                f"!(println! (cycle5-pln withdrawn-{i} (PLN.Query () (get-state belief-state) (Conclusion ref {other}) 0 40 40)))",
            ]
        lines += [
            f"!(change-state! belief-state (TupleConcat (get-state belief-state) ({sentence})))",
            f"!(let ($tasks $beliefs) (PLN.Derive ({sentence}) (get-state belief-state) 12 40 40) (change-state! belief-state $beliefs))",
            f"!(println! (cycle5-pln retained-{i} (PLN.Query () (get-state belief-state) (Conclusion ref {meaning}) 0 40 40)))",
            f"!(println! (cycle5-pln alternative-{i} (PLN.Query () (get-state belief-state) (Conclusion ref {other}) 0 40 40)))",
            f"!(println! (cycle5-pln rebuild-{i} (PLN.Query ({rules} {sentence}) (Conclusion ref {meaning}) 12 40 40)))",
        ]
    return "\n".join(lines) + "\n"


def run(root, petta):
    root = Path(root)
    petta = Path(petta).resolve()
    out = root / "pln"
    out.mkdir(exist_ok=True)
    sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=petta, text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=petta, text=True
    ).strip()
    if sha != REVISION or dirty:
        raise ValueError("A clean frozen PeTTa checkout is required")
    code = program(petta)
    path = out / "retained-state.metta"
    path.write_text(code)
    start = time.perf_counter()
    result = subprocess.run(
        ["bash", str(petta / "run.sh"), str(path.resolve())],
        cwd=petta,
        capture_output=True,
        text=True,
        timeout=120,
    )
    (out / "stdout.log").write_text(result.stdout)
    (out / "stderr.log").write_text(result.stderr)
    clean_stdout = re.sub(r"\x1b\[[0-9;]*m", "", result.stdout)
    lines = [
        line for line in clean_stdout.splitlines() if line.startswith("(cycle5-pln")
    ]
    if result.returncode:
        raise RuntimeError("PeTTa execution failed; raw logs preserved")
    parsed = {}
    for line in lines:
        match = re.fullmatch(r"\(cycle5-pln ([\w-]+) (.*)\)", line)
        if not match:
            raise ValueError("Unexpected PeTTa output")
        parsed[match[1]] = match[2]
    errors = []
    values = []
    for i in range(32):
        before = parsed.get(f"retained-{i}")
        rebuilt = parsed.get(f"rebuild-{i}")
        if not before or before == "()" or not rebuilt or rebuilt == "()":
            errors.append(f"missing-inference-{i}")
            continue
        a = re.search(r"\(stv ([\d.eE+-]+) ([\d.eE+-]+)\)", before)
        b = re.search(r"\(stv ([\d.eE+-]+) ([\d.eE+-]+)\)", rebuilt)
        if not a or not b:
            errors.append(f"malformed-truth-{i}")
            continue
        delta = max(abs(float(x) - float(y)) for x, y in zip(a.groups(), b.groups()))
        values.append(
            dict(
                cycle=i,
                retained=list(map(float, a.groups())),
                rebuilt=list(map(float, b.groups())),
                difference=delta,
            )
        )
        if delta > 1e-10:
            errors.append(f"drift-{i}")
        if parsed.get(f"alternative-{i}") != "()":
            errors.append(f"alternative-{i}")
        if i and parsed.get(f"withdrawn-{i}") != "()":
            errors.append(f"withdrawal-{i}")
    conversion, cal = calibration()
    report = dict(
        status="PASS" if not errors else "FAIL",
        revision=sha,
        clean_checkout=True,
        cycles=32,
        seconds=time.perf_counter() - start,
        program_hash=digest(code),
        results=values,
        failures=errors,
        max_truth_drift=max((v["difference"] for v in values), default=None),
        mechanism="One PeTTa process with retained PLN.Derive belief tuple. Withdraw all stamped dependents, append corrected premise, re-infer two-hop conclusions, compare fresh rebuild.",
        withdrawal_owner="Explicit application stamp pruning; no claim that PLN automatically retracts stale beliefs",
        calibration=cal,
        conversion_id=conversion.calibration_id,
        posterior_is_pln_truth=False,
        scope="Locked authored graph; no natural-language truth calibration or hosted LLM invocation",
        raw_results=lines,
    )
    save(root / "pln-results.json", report)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in {"results", "raw_results"}}
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-5")
    p.add_argument("--petta", required=True)
    a = p.parse_args()
    run(a.root, a.petta)
