"""Cycle 15 preregistered gates. Failures and unavailable evidence are outcomes."""

FAMILY = [
    "usable_attachment_recall",
    "argument_f1",
    "role_f1",
    "grouping_f1",
    "relation_f1",
]
CONTRACT = dict(
    seed=15,
    bootstrap_replicates=10000,
    source_minimum=30,
    alpha=0.05,
    family=FAMILY,
    correction="Bonferroni two-sided .05/5",
    admission_gain=0.05,
    grouping_gain=0.05,
    noninferiority_margin=0.02,
    tool_seconds=5,
    batch_seconds=240,
    runtime_repetitions=3,
    runtime_cells=["loaded-ordinary", "loaded-warm-correction"],
    exact_limit=4096,
    beam_width=8,
    candidate_cap=32,
    output_cap=8,
    selective_precision_lower=0.8,
    selective_coverage=0.2,
    independent_gain=0.05,
)


def gain(point, lower, threshold=0.05, fresh=False):
    if not fresh:
        return "UNAVAILABLE_FRESH_COHORT"
    return "PASS" if point >= threshold and lower > 0 else "FAIL"


def select(summary):
    """Complete-frame development quality, NI on argument/role; reference eligible."""
    frozen = ["reference", "context-10-0/independent"]
    comparator = max(
        frozen,
        key=lambda n: (
            summary[n]["metrics"]["grouping"]["macro_f1"],
            summary[n]["metrics"]["role"]["macro_f1"],
            n == "reference",
        ),
    )
    base = summary[comparator]["metrics"]
    eligible = []
    for name, value in summary.items():
        m = value["metrics"]
        if (
            all(
                m[k]["macro_f1"] >= base[k]["macro_f1"] - 0.02
                for k in ["argument", "role"]
            )
            and value.get("failures", 0) == 0
        ):
            eligible.append(name)
    winner = max(
        eligible,
        key=lambda n: (
            summary[n]["metrics"]["grouping"]["macro_f1"],
            summary[n]["metrics"]["role"]["macro_f1"],
            -(
                0
                if n == "reference"
                else 1
                if n == "context-10-0/independent"
                else 2
                if n == "admission-only"
                else 3
            ),
            -summary[n].get("seconds", 0),
        ),
    )
    return winner, comparator
