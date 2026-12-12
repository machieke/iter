"""Freeze development-only choices, source/model hashes and blocked calibration."""

import json
import subprocess
from pathlib import Path
from datetime import datetime, timezone
from .cycle4_corpus import save
from .cycle8_corpus import sha

ROOT = Path(".semantic/cycle-13")
DOC = Path("docs/semantic-perception")


def run():
    selector = json.loads((ROOT / "selector-development/results.json").read_text())
    roles = json.loads((ROOT / "roles-development/results.json").read_text())
    identity = json.loads((ROOT / "identity-development/results.json").read_text())
    neighborhoods = json.loads(
        (ROOT / "neighborhoods-development-optimized/results.json").read_text()
    )
    predicates = json.loads(
        (ROOT / "relations-development-batched/results.json").read_text()
    )
    baseline = identity["summary"]["lexical/16"]
    policies = [
        "none",
        "lexical",
        "contextual",
        "learned",
        "fused",
        "selected",
        "joint",
    ]
    eligible = [
        (k, v)
        for k, v in identity["summary"].items()
        if "/" in k and v["micro_precision"] > baseline["micro_precision"]
    ]
    winner = (
        min(
            eligible,
            key=lambda t: (
                -t[1]["macro_f1"],
                int(t[0].split("/")[1]),
                policies.index(t[0].split("/")[0]),
            ),
        )
        if eligible
        else ("none/8", identity["summary"]["none/8"])
    )
    policy, bound = winner[0].split("/")
    classifiers = [
        (k, v)
        for k, v in predicates["summary"].items()
        if k.startswith("gold/") and k != "gold/gold-predicate"
    ]
    classifier = min(
        classifiers, key=lambda kv: (-kv[1]["macro_positive_accuracy"], kv[0])
    )[0].split("/")[1]
    baseline_composition = max(
        ["frozen-composition", "composition"],
        key=lambda x: roles["summary"][x]["metrics"]["role"]["macro_f1"],
    )
    # The independent and joint policies tie on development; preserve the joint diagnostic arm.
    source_paths = subprocess.check_output(
        [
            "git",
            "ls-files",
            "perception",
            "experiments/semantic",
            "tests",
            "tools/semantic_atoms.py",
            "utils.py",
            "iter.metta",
        ],
        text=True,
    ).splitlines()
    model_paths = [
        p
        for d in ["selector-fits", "relation-fits", "relation-variants"]
        for p in (ROOT / d).glob("*.npz")
        if not p.name.startswith("training")
    ]
    source_paths += [str(p) for p in model_paths]
    source_paths += [
        str(DOC / f"cycle-13-{name}.json")
        for name in [
            "component-data-lock",
            "role-data-lock",
            "registration-selection",
            "encoder-lock",
            "calibration-lock",
            "selector-development",
        ]
    ]
    source_paths += [str(DOC / "cycle-13-protocol.md")]
    lock = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        baseline="3ee271c6a039135efe1b0823cb8f6a454cf3b97a",
        pre_freeze_head=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        registration=dict(policy="high-recall", cap=512),
        selector=selector["winner"],
        selector_eligible=selector["eligible"],
        composition=dict(
            policy="joint",
            baseline=baseline_composition,
            selector="syntax",
            selected_budget=64,
            learned_role_model=False,
            development_independent_equals_joint=True,
        ),
        identity=dict(
            policy=policy, bound=int(bound), baseline="lexical/16", calibrated=False
        ),
        relations=dict(
            policy=neighborhoods["winner"],
            limit=256,
            classifier=classifier,
            baseline="ranked/linear",
            native_frontier="All policies use bounded native frontiers; global plan caps pairs before fair per-anchor dispatch",
        ),
        independent_gates="BLOCKED_ANNOTATION",
        seeds=[0, 1, 2],
        bootstrap=dict(replicates=10000, seed=13, family=12, min_groups=20),
        source_hashes={p: sha(p) for p in sorted(set(source_paths))},
    )
    save(DOC / "cycle-13-selection.json", lock)
    print(json.dumps({k: v for k, v in lock.items() if k != "source_hashes"}, indent=2))


if __name__ == "__main__":
    run()
