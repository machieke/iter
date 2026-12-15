"""Immutable packet audit and a portable blinded pilot; no generated reviews."""

import csv
import json
import re
import shutil
from collections import Counter
from pathlib import Path
from perception.annotation_review import (
    validate_collection,
    blind_prefix,
    exchange_schema,
    blank_labels,
)
from perception.contracts import digest
from .cycle4_corpus import save
from .cycle8_corpus import NearIndex, sha
from .cycle15_common import ROOT, OLD, PUBLIC


def run():
    original = OLD / "annotation/blind-packet.jsonl"
    manifest = json.loads((PUBLIC / "cycle-14-annotation-manifest.json").read_text())
    assert sha(original) == manifest["packet_sha256"]
    rows = [json.loads(line) for line in original.read_text().splitlines()]
    validate_collection(rows)
    assert len(rows) == len({r["source_group"] for r in rows}) == 300
    assert all(not r["reviews"] and not any(r["labels"].values()) for r in rows)
    output = ROOT / "annotation-pilot"
    output.mkdir(parents=True, exist_ok=False)
    pilot = []
    for split in ["train", "development"]:
        for sequence, count in [(False, 10), (True, 5)]:
            pool = [
                r
                for r in rows
                if r["split"] == split and (len(r["turns"]) > 1) == sequence
            ]
            pilot.extend(
                sorted(pool, key=lambda r: digest(["cycle15-pilot", r["id"]]))[:count]
            )
    validate_collection(pilot)
    assert len(pilot) == 30
    form = output / "review-form.jsonl"
    form.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pilot))
    save(output / "annotation-schema.json", exchange_schema())
    save(
        output / "adjudication-template.json",
        dict(
            reviewer_id="REPLACE_WITH_ADJUDICATOR_ID",
            rationale="RECORD_DISAGREEMENT_AND_SOURCE_EVIDENCE",
            preserved_alternatives=[],
            labels=blank_labels(),
        ),
    )
    save(
        output / "review-provenance-template.json",
        dict(
            reviewer_id="REPLACE_WITH_PSEUDONYM",
            timestamp="REPLACE_WITH_UTC_TIMESTAMP",
            method="human_blind_first_pass",
            independence_declaration="REPLACE_WITH_ACTUAL_DECLARATION",
            saw_model_predictions=False,
            labels=blank_labels(),
        ),
    )
    shutil.copyfile(OLD / "annotation/LICENSE", output / "LICENSE")
    shutil.copyfile(OLD / "annotation/README.md", output / "UPSTREAM_README.md")
    with (output / "turns.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["item", "split", "prefix", "turn_id", "speaker", "text", "review_status"]
        )
        for row in pilot:
            for turn in row["turns"]:
                writer.writerow(
                    [
                        row["id"],
                        row["split"],
                        row["prefix"],
                        turn["id"],
                        turn["speaker"],
                        turn["text"],
                        "UNREVIEWED",
                    ]
                )
    for i, row in enumerate(pilot):
        directory = output / "prefixes" / f"item-{i + 1:02}"
        directory.mkdir(parents=True)
        for prefix in range(1, len(row["turns"]) + 1):
            view = blind_prefix(row, prefix)
            (directory / f"prefix-{prefix:02}.jsonl").write_text(
                json.dumps(view, ensure_ascii=False) + "\n"
            )
            text = f"Item {i + 1:02}; visible prefix {prefix}; {row['split']}\n\n"
            for turn in view["turns"]:
                text += f"Turn {turn['index']} | {turn['speaker']} | {turn['id']}\n{turn['text']}\n\n"
            (directory / f"prefix-{prefix:02}.txt").write_text(text)
    guide = (PUBLIC / "cycle-14-annotation-guide.md").read_text()
    introduction = """# Blinded pilot review handoff — Cycle 15

This is a coordinator bundle. Do not send the whole folder or archive to a reviewer; distribute only the assigned visible prefix as instructed below. It contains 20 standalone messages and 10 sequences from the existing training/development packet, with no model output or proposed gold. All come from MultiWOZ2.2 task-oriented dialogues. No review has been completed.

Coordinator: assign one item/prefix at a time from `prefixes/`. Deliver its `.txt` and matching `.jsonl` only. Do not send future prefix files, the full `turns.csv`, or the full form to someone scoring an earlier prefix. Lock the earlier first pass before supplying clarification. `review-form.jsonl` is the exact full-prefix form for these 30 source groups; earlier-prefix forms are immutable derivatives and do not change the original packet/split. Never overwrite the master packet.

Reviewer: read the visible text, mark code-point spans, identity/nonlinks, frame-specific roles, directed relations, source support, scope, corrections and answerable/unresolved questions. Keep uncertain alternatives. False completeness masks mean unreviewed/partial, never negative. Preserve each independent first pass using the provenance template; templates are placeholders, not actual reviewer declarations. Technical native projections are completed separately after blind judgments. Human questions can retain an unprojected read-only pattern until that mapping is supplied; missing mappings remain explicit evaluation losses.

Return a new `reviewed.jsonl` with original text/hash/split/source fields intact, actual provenance, original individual labels and any adjudication. One independent review suffices for this pilot; the sealed final quality set needs two distinct independent reviews and ambiguity-preserving adjudication. Import from the repository with:

```sh
.venv-semantic/bin/python -m perception.annotation_review reviewed.jsonl --reviewed --output .semantic/cycle-15/annotation-import-v1.jsonl
```

Validate the unreviewed form with the same command without `--reviewed` or `--output`. The importer refuses overwriting an existing destination. Archive individual first passes; keep native schema projections in a separate file keyed by label ID. Supported relationship projections must use `native-answers-v15`, complete required scope/roles and active evidence. A classifier hypothesis is not evidence of support.

The exact next human action is to assign these blinded pilot prefixes to independent reviewers and return their completed immutable forms. No reviewers were contacted, no labels were bought, and the reviewed count is zero. License and pinned upstream provenance are included. The detailed labeling guide follows; its Cycle 14 packet paths identify the unchanged master.

"""
    (output / "REVIEW_GUIDE.md").write_text(introduction + guide)
    rules = dict(
        ambiguity_cues=r"\b(it|they|them|which|either)\b",
        explicit_nonlink_cues=r"\b(different|not the same|another)\b",
        event_direction_cues=r"\b(book|find|arrive|leave|take|send|reserve)\b",
        quantity_time_cues=r"\b\d+\b|\b(monday|tuesday|tomorrow|today|people|nights)\b",
        negation_cues=r"\b(no|not|never|don't|doesn't)\b",
        attribution_cues=r"\b(said|told|says|according)\b",
        modality_cues=r"\b(might|may|could|would|should)\b",
        correction_cues=r"\b(actually|instead|i meant|rather)\b",
    )
    coverage = {
        key: sum(
            bool(re.search(pattern, "\n".join(t["text"] for t in r["turns"]), re.I))
            for r in pilot
        )
        for key, pattern in rules.items()
    }
    coverage.update(
        unsupported_relationships="UNREVIEWED_REQUIRES_HUMAN",
        genuinely_unresolved_prefixes="UNREVIEWED_REQUIRES_HUMAN",
    )
    near = NearIndex()
    exposed = json.loads(Path(".semantic/cycle-8/multiwoz-corpus.json").read_text())
    exposed_groups = set()
    for values in exposed.values():
        for row in values:
            exposed_groups.add(row["id"])
            near.add("\n".join(t["text"] for t in row["turns"]))
    audit = []
    seen_prefix = {}
    for row in rows:
        text = "\n".join(t["text"] for t in row["turns"])
        prefix_collisions = []
        for i in range(1, len(row["turns"]) + 1):
            key = digest("\n".join(t["text"] for t in row["turns"][:i]))
            if key in seen_prefix and seen_prefix[key][0] != row["source_group"]:
                prefix_collisions.append(
                    dict(prefix=i, other_split=seen_prefix[key][1])
                )
            seen_prefix[key] = (row["source_group"], row["split"])
        audit.append(
            dict(
                id=row["id"],
                split=row["split"],
                whole_source_exposed=row["source_group"] in exposed_groups,
                whole_near_exposure=near.match(text),
                prefix_collisions=prefix_collisions,
            )
        )
    assert sha(original) == manifest["packet_sha256"]
    status = dict(
        packet_sha256=sha(original),
        original_packet_unchanged=True,
        source_groups=300,
        splits=dict(Counter(r["split"] for r in rows)),
        pilot=dict(messages=20, sequences=10, source_groups=30, final_items=0),
        reviewed=dict(messages=0, sequences=0),
        calibration="BLOCKED_ANNOTATION",
        graph_quality="BLOCKED_ANNOTATION",
        query_utility="BLOCKED_ANNOTATION",
        coverage=coverage,
        coverage_status="Regex cues are tentative sampling aids, not gold or evidence that the phenomenon is semantically present",
        absent_cues=[k for k, v in coverage.items() if v == 0],
        exposure_audit=audit,
        next_human_action="Assign prefix-isolated pilot files to independent reviewers; return actual blinded first-pass forms, then double-review/adjudicate the sealed final set. No contact authorized/performed.",
        private_handoff=str(output),
        files={
            str(p.relative_to(output)): sha(p) for p in output.rglob("*") if p.is_file()
        },
    )
    save(PUBLIC / "cycle-15-annotation-handoff.json", status)
    print(
        json.dumps(
            {k: v for k, v in status.items() if k not in {"files", "exposure_audit"}}
        ),
        flush=True,
    )


if __name__ == "__main__":
    run()
