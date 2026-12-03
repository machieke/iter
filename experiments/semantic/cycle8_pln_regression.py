"""Actual retained PLN regression with cyclic rules and overlapping source stamps."""

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from perception.contracts import digest

from .cycle4_corpus import save
from .cycle5_pln import REVISION


def run(root, petta):
    root, petta = Path(root), Path(petta).resolve()
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=petta, text=True
    ).strip()
    if (
        revision != REVISION
        or subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=petta, text=True
        ).strip()
    ):
        raise ValueError("Pinned clean PeTTa runtime required")
    output = root / "pln-cycle-regression"
    output.mkdir(exist_ok=True)
    if (output / "program.metta").exists():
        raise ValueError("Preserve previous regression attempts with a distinct root")
    lib = petta / "lib/lib_pln"
    if any(c.isspace() or c in '()"' for c in str(lib)):
        raise ValueError("Unsafe runtime path")
    rules = []
    for cue, meaning, stamp in [("river", "riverbank", 10), ("cash", "finance", 20)]:
        for left, right, number in [
            (f"(Cue ref {cue})", f"(Compatible ref {meaning})", stamp),
            (f"(Compatible ref {meaning})", f"(Conclusion ref {meaning})", stamp + 1),
            (f"(Conclusion ref {meaning})", f"(Compatible ref {meaning})", stamp + 2),
        ]:
            rules.append(
                f"(Sentence ((Implication {left} {right}) (stv 0.9 0.9)) ({number}))"
            )
    facts = {
        100: "(Sentence ((Cue ref river) (stv 0.9 0.8)) (100))",
        200: "(Sentence ((Cue ref cash) (stv 0.95 0.8)) (200))",
        300: "(Sentence ((Cue ref river) (stv 0.6 0.7)) (300))",
    }
    stages = [
        ("initial", [100], []),
        ("duplicate-same-stamp", [100], [100]),
        ("conflicting-candidate-source", [100, 200], []),
        ("withdraw-river-source", [200], []),
        ("withdraw-all", [], []),
        ("independent-river-source", [300], []),
        ("independent-same-candidate-sources", [100, 300], []),
        ("withdraw-one-same-candidate-source", [100], []),
        ("final-withdrawal", [], []),
    ]
    rule_text = " ".join(rules)
    lines = [
        f"!(import! &self {lib})",
        "(= (prune $beliefs $withdrawn) (collapse (let (Sentence $x $stamp) (superpose $beliefs) (if (StampDisjoint $stamp $withdrawn) (Sentence $x $stamp) (empty)))))",
        f"!(bind! belief-state (new-state ({rule_text})))",
    ]
    previous = set()
    for i, (_, active, repeats) in enumerate(stages):
        removed = previous - set(active)
        if removed:
            stamps = " ".join(map(str, sorted(removed)))
            lines.append(
                f"!(change-state! belief-state (prune (get-state belief-state) ({stamps})))"
            )
        added = sorted(set(active) - previous) + repeats
        if added:
            incoming = " ".join(facts[s] for s in added)
            lines += [
                f"!(change-state! belief-state (TupleConcat (get-state belief-state) ({incoming})))",
                f"!(let ($tasks $beliefs) (PLN.Derive ({incoming}) (get-state belief-state) 12 40 40) (change-state! belief-state $beliefs))",
            ]
        accepted = " ".join(facts[s] for s in active)
        for candidate in ("riverbank", "finance"):
            lines += [
                f"!(println! (cycle8-retained {i} {candidate} (PLN.Query () (get-state belief-state) (Conclusion ref {candidate}) 0 40 40)))",
                f"!(println! (cycle8-rebuild {i} {candidate} (PLN.Query ({rule_text} {accepted}) (Conclusion ref {candidate}) 12 40 40)))",
            ]
        previous = set(active)
    code = "\n".join(lines) + "\n"
    program = output / "program.metta"
    program.write_text(code)
    started = time.perf_counter()
    completed = subprocess.run(
        ["bash", str(petta / "run.sh"), str(program.resolve())],
        cwd=petta,
        capture_output=True,
        text=True,
        timeout=300,
    )
    (output / "stdout.log").write_text(completed.stdout)
    (output / "stderr.log").write_text(completed.stderr)
    if completed.returncode:
        raise RuntimeError("Actual cyclic PLN regression execution failed")
    clean = re.sub(r"\x1b\[[0-9;]*m", "", completed.stdout)
    parsed = {}
    for line in clean.splitlines():
        match = re.fullmatch(
            r"\(cycle8-(retained|rebuild) (\d+) (riverbank|finance) (.*)\)", line
        )
        if match:
            key = (match[1], int(match[2]), match[3])
            if key in parsed:
                raise ValueError("Duplicate PLN output key")
            parsed[key] = sorted(
                tuple(map(float, pair))
                for pair in re.findall(r"\(stv ([\d.eE+-]+) ([\d.eE+-]+)\)", match[4])
            )
    expected = {
        (kind, i, candidate)
        for kind in ("retained", "rebuild")
        for i in range(len(stages))
        for candidate in ("riverbank", "finance")
    }
    if set(parsed) != expected:
        raise ValueError("Cyclic PLN output coverage differs")
    comparisons = []
    for i, (name, active, _) in enumerate(stages):
        for candidate in ("riverbank", "finance"):
            a, b = parsed["retained", i, candidate], parsed["rebuild", i, candidate]
            expected_support = bool(
                set(active) & ({100, 300} if candidate == "riverbank" else {200})
            )
            difference = (
                max(
                    (abs(x - y) for aa, bb in zip(a, b) for x, y in zip(aa, bb)),
                    default=0.0,
                )
                if len(a) == len(b)
                else None
            )
            comparisons.append(
                dict(
                    stage=name,
                    active_source_stamps=active,
                    candidate=candidate,
                    retained=a,
                    rebuild=b,
                    maximum_truth_difference=difference,
                    expected_support=expected_support,
                    agrees=difference is not None
                    and difference <= 1e-10
                    and bool(a) == expected_support
                    and bool(b) == expected_support,
                )
            )
    report = dict(
        status="PASS" if all(c["agrees"] for c in comparisons) else "FAIL",
        revision=revision,
        program_hash=digest(code),
        seconds=time.perf_counter() - started,
        stage_count=len(stages),
        candidate_comparisons=len(comparisons),
        rule_cycles=2,
        tolerance=1e-10,
        comparisons=comparisons,
        withdrawal_owner="Application prunes every belief carrying any withdrawn source stamp; PLN does not automatically retract sources",
        source_conflict="Simultaneous supports for incompatible candidate interpretations; no independently annotated logical contradiction gold",
        repeated_evidence="Same source stamp repeated; independent sources use distinct stamps",
        scope="Authored engine mechanics; no natural semantic utility or probability calibration claim",
    )
    save(root / "pln-cycle-regression-results.json", report)
    save("docs/semantic-perception/cycle-8-pln-cycle-regression.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-8")
    p.add_argument("--petta", required=True)
    a = p.parse_args()
    run(a.root, a.petta)
