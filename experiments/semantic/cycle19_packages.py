"""Finite post-freeze cohort matrix; fixed names preserve every failed attempt."""

from .cycle19_accept import execute
from .cycle19_common import ROOT, assert_frozen
from .cycle4_corpus import save


def schedule():
    rows = []
    for number in [1, 2]:
        rows.append(
            dict(
                name=f"history-confirmation-{number}",
                kind="worker",
                profile="S19",
                phase="historical",
                combined=True,
                timeout=1800,
            )
        )
    rows.append(
        dict(
            name="acceptance-development-S19",
            kind="worker",
            profile="S19",
            phase="development",
            timeout=1800,
        )
    )
    rows.append(
        dict(
            name="acceptance-legacy-S19",
            kind="worker",
            profile="S19",
            phase="legacy",
            timeout=3600,
        )
    )
    for phase in ["variants", "reference_development", "reference_variants"]:
        for profile in ["S18", "S19"]:
            rows.append(
                dict(
                    name=f"acceptance-{phase}-{profile}",
                    kind="worker",
                    profile=profile,
                    phase=phase,
                    timeout=1800,
                )
            )
    for split in ["development", "regression"]:
        rows.append(
            dict(
                name=f"components-{split}", kind="components", split=split, timeout=2400
            )
        )
    for mode, profile in [
        ("faults", "S19"),
        ("parity", "S19"),
        ("parity", "R19"),
        ("neural", "S19"),
    ]:
        rows.append(
            dict(
                name=f"verification-{mode}-{profile}",
                kind="verify",
                mode=mode,
                profile=profile,
                timeout=1200,
            )
        )
    return rows


def main():
    lock = assert_frozen()
    assert lock["package_schedule"] == schedule()
    outcomes = []
    for row in schedule():
        assert_frozen()
        dest = str((ROOT / row["name"]).resolve())
        if row["kind"] == "worker":
            args = [
                "-m",
                "experiments.semantic.cycle19_worker",
                "--output",
                dest,
                "--profile",
                row["profile"],
                "--phase",
                row["phase"],
                "--frozen",
            ]
            if row.get("combined"):
                args.append("--combined")
        elif row["kind"] == "components":
            args = [
                "-m",
                "experiments.semantic.cycle19_components",
                "--output",
                dest,
                "--split",
                row["split"],
                "--arms",
                "S18,S19",
            ]
        else:
            args = [
                "-m",
                "experiments.semantic.cycle19_verify",
                "--output",
                dest,
                "--mode",
                row["mode"],
                "--profile",
                row["profile"],
            ]
        outcomes.append(
            dict(package=row, result=execute(row["name"], args, timeout=row["timeout"]))
        )
        save(ROOT / "package-execution.json", outcomes)


if __name__ == "__main__":
    main()
