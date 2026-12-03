"""Pre-fitting Cycle 8 identities, cell accounting and resource declarations."""

import itertools
import json
import platform
import re
import subprocess
from pathlib import Path

from .cycle4_corpus import save
from .cycle6_corpus import sha

BASELINE = "c709c1172e63880dcce2b735cc937f391515a9ce"
ROOT = Path(".semantic/cycle-8")
PUBLIC = Path("docs/semantic-perception")
METRICS = ("diagonal", "lowrank", "full", "map", "joint", "householder")
STUDENTS = (
    "orthogonal",
    "ridge",
    "residual-fullkl",
    "linear-fullkl",
    "shared-fullkl",
    "residual-sampled",
    "residual-pairwise",
    "residual-supervised",
    "native-supervised",
)


def create():
    if (
        subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        != BASELINE
    ):
        raise ValueError("Preregistration requires the declared baseline")
    for name in ("baseline-tests", "baseline-cached-refits", "fresh-corpus-packaging"):
        assert (
            json.loads((ROOT / "jobs" / (name + ".json")).read_text())["status"]
            == "COMPLETED"
        )
    match = re.search(
        r"(\d+) passed in ([\d.]+)s", (ROOT / "jobs/baseline-tests.log").read_text()
    )
    assert match and int(match[1]) == 200
    save(
        PUBLIC / "cycle-8-baseline-tests.json",
        dict(
            status="PASS",
            revision=BASELINE,
            passed=200,
            seconds=float(match[2]),
            clean_checkout=json.loads((ROOT / "baseline-worktree.json").read_text())[
                "path"
            ],
            reused_environment=True,
        ),
    )
    save(
        PUBLIC / "cycle-8-baseline-refits.json",
        json.loads((ROOT / "baseline-refits.json").read_text()),
    )
    corpus = json.loads((ROOT / "corpus-summary.json").read_text())
    save(PUBLIC / "cycle-8-corpus.json", corpus)
    (PUBLIC / "cycle-8-split-manifest.json.gz").write_bytes(
        (ROOT / "manifest.json.gz").read_bytes()
    )
    save(
        PUBLIC / "cycle-8-resource-plan.json",
        dict(
            limits=json.loads((ROOT / "resource-limits.json").read_text()),
            numerical_tier=json.loads((ROOT / "numerical-tier.json").read_text()),
            neural_tier="Starts with first new forward; never reset; ten-minute verification reserve",
            highwidth_tier="Separate admission required; previous complete pair forecast 30332.98 seconds; no paid resources authorized",
            hardware=subprocess.check_output(["lscpu"], text=True),
            python=platform.python_version(),
            free_bytes=subprocess.check_output(["df", "-B1", "."], text=True),
            monitored_scope="Cycle 8 artifacts and registered process trees; prior weights/caches reused, installed environment tracked separately",
            api_spend_authorized_usd=0,
        ),
    )
    views = {}
    for model, mode in enumerate(("final-token", "native-layer12-first", "native")):
        p = Path(".semantic/cycle-7/vectors") / f"{model}-{mode}" / "identity.json"
        views[str(model)] = dict(
            identity=json.loads(p.read_text()), identity_file_sha256=sha(p)
        )
    save(ROOT / "model-view-lock.json", views)
    save(PUBLIC / "cycle-8-model-view-lock.json", views)
    source = json.loads((ROOT / "new-sources/acquisition.json").read_text())
    save(PUBLIC / "cycle-8-source-acquisition.json", source)
    cells = []

    def add(package, key, **identity):
        cells.append(dict(id=key, package=package, status="PLANNED", **identity))

    for a, b in itertools.permutations(range(3), 2):
        for seed in range(3):
            for kind in (
                "selected",
                "baseline",
                "orthogonal",
                "ridge",
                "selected-symmetric",
                "selected-source",
                "selected-target",
                "baseline-conditioned",
            ):
                add(
                    "WP02",
                    f"frozen-{a}-{b}-{seed}-{kind}",
                    source=a,
                    target=b,
                    seed=seed,
                    kind=kind,
                )
            for kind in METRICS:
                add(
                    "WP03",
                    f"metric-{a}-{b}-{seed}-{kind}",
                    source=a,
                    target=b,
                    seed=seed,
                    kind=kind,
                )
    for model, seed in itertools.product(range(3), range(3)):
        for kind in ("diagonal", "lowrank", "full", "map"):
            add(
                "WP03",
                f"native-metric-{model}-{seed}-{kind}",
                source=model,
                target=model,
                seed=seed,
                kind=kind,
            )
        for kind in STUDENTS:
            add(
                "WP04",
                f"student-{model}-{seed}-{kind}",
                model=model,
                seed=seed,
                kind=kind,
            )
        for basis, width in itertools.product(
            ("psd-adaptation", "orthogonal", "pca", "random", "mrl"),
            (64, 128, 256, 512, 1024),
        ):
            add(
                "WP06",
                f"width-{model}-{seed}-{basis}-{width}",
                model=model,
                seed=seed,
                basis=basis,
                width=width,
            )
    for model, policy in itertools.product(
        range(3), ("fixed-256", "conditional", "global", "random")
    ):
        add("WP06", f"router-{model}-{policy}", model=model, policy=policy)
    for inventory, storage, batch, seed, width in itertools.product(
        ("fresh", "cycle7-13151", "cycle6-real"),
        ("resident", "file"),
        (1, 16),
        range(3),
        (64, 128, 256, 512, 1024),
    ):
        add(
            "WP07",
            f"index-{inventory}-{storage}-{batch}-{seed}-{width}",
            inventory=inventory,
            storage=storage,
            batch=batch,
            seed=seed,
            width=width,
        )
    for arm, split in itertools.product(
        ("conservative", "parser", "coref", "unconstrained", "constrained", "gold"),
        ("calibration", "development", "final"),
    ):
        add("WP08", f"observation-{arm}-{split}", arm=arm, split=split)
    for arm, method, relation in itertools.product(
        ("automatic", "gold"),
        ("unary", "pairwise", "factor", "pln"),
        ("neutral", "shuffled", "supported"),
    ):
        add(
            "WP10/11",
            f"graph-{arm}-{method}-{relation}",
            arm=arm,
            method=method,
            relation=relation,
        )
    for name in (
        "register",
        "view-replacement",
        "missing-view",
        "upgrade-stale-transform",
        "rollback",
        "concurrent-read",
        "serialization-restart",
        "deterministic-replay",
        "symbolic-retrieval",
    ):
        add("WP05", "memory-" + name)
    for arm, update in itertools.product(
        ("conservative", "parser", "gold"), ("snapshot", "incremental", "hybrid")
    ):
        add("WP13", f"dialogue-{arm}-{update}")
    for policy in (
        "base",
        "always-episodic",
        "conditional",
        "fixed",
        "random",
        "abstain",
    ):
        add("WP13", "active-" + policy)
    for name in (
        "lexical",
        "scope",
        "unresolved",
        "relations",
        "corrections",
        "human-review",
    ):
        add("WP09", "annotation-" + name)
    for name in (
        "native",
        "matched-native",
        "student",
        "two-native",
        "three-native",
        "equal-cost-router",
    ):
        add("WP04", "retrieval-control-" + name)
    for name in ("temperature", "margin", "dispersion", "disagreement"):
        add("WP12", "calibration-" + name)
    for n in (1000, 5000, 10000, 25000, 50000):
        add("WP14", "highwidth-4096-" + str(n), n=n, width=4096)
    for name in (
        "resume-contract",
        "padding-diagnosis-plan",
        "higher-widths",
        "paid-compute",
    ):
        add("WP14", "highwidth-" + name)
    for name in (
        "baseline",
        "power",
        "leakage",
        "numerical",
        "fresh-tests",
        "fresh-fits",
        "fresh-corpus",
        "fresh-inference",
        "worker-channel",
        "actual-pln",
        "publication",
    ):
        add("WP01/15", name)
    previous = json.loads((PUBLIC / "cycle-7-planned-cells.json").read_text())
    for cell in previous["cells"]:
        if cell["package"] == "WP05" and cell["status"] == "UNAVAILABLE":
            add(
                "WP02",
                "preserved-" + cell["id"],
                prior_status="UNAVAILABLE",
                reason="Missing exact Qwen 50k seed populations; frozen omission, no partial substitutes",
            )
    assert len({c["id"] for c in cells}) == len(cells)
    plan = dict(
        schema="cycle8-planned-v1",
        baseline=BASELINE,
        seeds=[0, 1, 2],
        cells=cells,
        neural_admission="Complete population forecast before inference",
        corpus=corpus,
        prior_final_training_allowed=False,
    )
    save(ROOT / "plan.json", plan)
    save(PUBLIC / "cycle-8-planned-cells-preregistered.json", plan)
    print("Registered", len(cells), "cells")


if __name__ == "__main__":
    create()
