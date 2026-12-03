"""Run frozen final evaluations only after exact committed locks and label release."""

import argparse
import os
from pathlib import Path

from .cycle7_lock import verify_final_locks
from .cycle7_resources import run


def main(root, petta):
    root = Path(root)
    verify_final_locks(root)
    if not (root / "final-label-release.json").exists():
        raise ValueError("Committed final-label release receipt required")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    python = ".venv-semantic/bin/python"
    tasks = [
        ("primary-final", "cycle7_primary", ["final"]),
        ("alignment-final", "cycle7_evaluate", ["final"]),
        ("joint-final", "cycle7_joint", ["final"]),
        ("width-final", "cycle7_width", ["final"]),
        ("dialogue-final", "cycle7_dialogue", ["final"]),
        ("pln-final", "cycle7_pln_quality", ["final", "--petta", petta]),
        ("relational-final", "cycle7_relational", ["final"]),
        ("grounding-comparison", "cycle7_grounding_compare", ["--petta", petta]),
        ("active-final", "cycle7_active", ["final"]),
        ("anytime-final", "cycle7_anytime", ["final"]),
    ]
    for name, module, args in tasks:
        run(
            root,
            name,
            [
                python,
                "-m",
                "experiments.semantic." + module,
                *args,
                "--root",
                str(root),
            ],
            False,
            14400,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-7")
    p.add_argument("--petta", required=True)
    a = p.parse_args()
    main(a.root, a.petta)
