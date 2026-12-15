"""Audit pinned source availability before fitting; do not rebrand exposed finals."""

import json
from collections import Counter
from pathlib import Path
from perception.contracts import digest
from .cycle4_corpus import save
from .cycle8_corpus import NearIndex, sha
from .cycle14_corpus import up_rows
from .cycle15_common import PUBLIC, OLD


def run():
    seen, near, hashes = set(), NearIndex(), {}
    for cycle in range(11, 15):
        p = Path(f".semantic/cycle-{cycle}/role-corpus.json")
        hashes[str(p)] = sha(p)
        for rows in json.loads(p.read_text()).values():
            for row in rows:
                seen.add(row["source"])
                near.add(row["text"])
    counts, eligible, sources = Counter(), set(), set()
    source = Path(".semantic/cycle-11/sources/up-english/en_ewt-up-test.conllu")
    pinned = json.loads((OLD / "role-data-lock.json").read_text())
    assert sha(source) == pinned["source_sha256"][source.name]
    for comments, tokens, group in up_rows(source):
        sources.add(group)
        reason = None
        if group in seen:
            reason = "exposed_source"
        elif comments.get("propbank") or not group or any(len(t) < 11 for t in tokens):
            reason = "missing_annotation"
        else:
            triggers = sum(t[10] != "_" for t in tokens)
            if any(len(t) != 11 + triggers for t in tokens):
                reason = "column_mismatch"
            elif near.match(" ".join(t[1] for t in tokens)):
                reason = "near_duplicate"
        counts[reason or "eligible"] += 1
        if reason is None:
            eligible.add(group)
    if len(eligible) >= 30:
        raise RuntimeError(
            "Untouched source availability requires explicit cohort construction before fitting"
        )
    reused = {}
    for dataset in ["role", "component"]:
        lock = json.loads((OLD / f"{dataset}-data-lock.json").read_text())
        reused.update({str(OLD / k): v for k, v in lock["artifacts"].items()})
    result = dict(
        status="UNAVAILABLE_FRESH_COHORT",
        target=96,
        minimum=30,
        role=dict(
            untouched_groups=len(eligible),
            test_groups=len(sources),
            row_exclusions=dict(counts),
            untouched_source_hashes=sorted(digest(s) for s in eligible),
            source_sha256=sha(source),
        ),
        relation=dict(
            untouched_groups=0,
            exposed_test_groups=500,
            pinned_audit_sha256=sha(OLD / "component-data-lock.json"),
        ),
        train=256,
        calibration=48,
        development=48,
        role_regression15=54,
        relation_regression=36,
        policy="Reuse C14 train/calibration/development unchanged; all historical finals regression only. No final labels opened for this audit.",
        prior_corpus_hashes=hashes,
        reused_artifacts=reused,
        annotation=dict(
            reviewed_messages=0, reviewed_sequences=0, status="BLOCKED_ANNOTATION"
        ),
    )
    save(PUBLIC / "cycle-15-data-lock.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    run()
