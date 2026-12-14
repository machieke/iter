"""Build a private blinded review queue from pinned, unexposed MultiWOZ sources."""

import csv
import json
from collections import Counter
from pathlib import Path
from perception.annotation_review import (
    SECTIONS,
    blank_labels,
    text_hash,
    validate_collection,
)
from perception.contracts import digest
from .cycle4_corpus import save
from .cycle8_aux_corpus import source_rows
from .cycle8_corpus import NearIndex, sha

ROOT = Path(".semantic/cycle-14/annotation")
SOURCE = Path(".semantic/cycle-8/new-sources/multiwoz")


def build():
    ROOT.mkdir(parents=True, exist_ok=False)
    old = json.loads(Path(".semantic/cycle-8/multiwoz-corpus.json").read_text())
    exposed = {r["id"] for rows in old.values() for r in rows}
    near = NearIndex()
    for rows in old.values():
        for r in rows:
            near.add("\n".join(t["text"] for t in r["turns"]))
    targets = {
        "train": (120, 60),
        "calibration": (20, 10),
        "development": (20, 10),
        "final": (40, 20),
    }
    rows = []
    manifest = []
    excluded = Counter()
    source_hashes = {}
    for split, (single, sequence) in targets.items():
        part = "train" if split == "train" else "test" if split == "final" else "dev"
        pool = []
        for p in sorted((SOURCE / part).glob("dialogues_*.json")):
            raw = source_rows(p)
            p.chmod(0o600)
            try:
                source_hashes[str(p)] = sha(p)
            finally:
                p.chmod(0)
            for d in raw:
                identifier = "multiwoz:" + part + ":" + d["dialogue_id"]
                if identifier in exposed:
                    excluded["prior_exposure"] += 1
                    continue
                if part == "dev" and (
                    int(digest(["annotation14", identifier]), 16) % 2 == 0
                ) != (split == "calibration"):
                    continue
                pool.append((identifier, d))
        counts = Counter()
        for identifier, d in sorted(pool, key=lambda x: digest(["annotation14", x[0]])):
            kind = "standalone" if counts["standalone"] < single else "sequence"
            if counts["standalone"] == single and counts["sequence"] == sequence:
                break
            turns = d["turns"][:1] if kind == "standalone" else d["turns"]
            if kind == "sequence" and len(turns) < 4:
                continue
            text = "\n".join(t["utterance"] for t in turns)
            if near.match(text):
                excluded["near_duplicate"] += 1
                continue
            near.add(text)
            rid = "review14:" + digest(identifier)
            row = dict(
                schema_version=1,
                id=rid,
                source_group=identifier,
                source="MultiWOZ2.2@fe0c8e65cfcd8462bd33c86e35f21addc84ca82b",
                license="MIT; pinned source LICENSE and README retained privately",
                split=split,
                version=1,
                prefix=len(turns),
                turns=[
                    dict(
                        id=rid + ":" + str(i),
                        speaker=t["speaker"],
                        text=t["utterance"],
                        text_hash=text_hash(t["utterance"]),
                        index=i,
                    )
                    for i, t in enumerate(turns)
                ],
                masks={k: False for k in SECTIONS},
                labels=blank_labels(),
                reviews=[],
                adjudication=None,
            )
            rows.append(row)
            counts[kind] += 1
            manifest.append(
                dict(
                    id=rid,
                    kind=kind,
                    source_group_hash=digest(identifier),
                    source=row["source"],
                    license=row["license"],
                    split=split,
                    text_hash=text_hash(text),
                    turns=len(turns),
                    chronology="Original published turn order; each online view truncates at its prefix",
                    exposure="Not in earlier packaged MultiWOZ cohorts; whole-text near-duplicate exclusion",
                    reviewed=False,
                )
            )
    validate_collection(rows)
    packet = ROOT / "blind-packet.jsonl"
    packet.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    packet.chmod(0o600)
    with (ROOT / "review-table.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "split", "prefix", "speaker", "text", "review_status"])
        for r in rows[:20]:
            w.writerow(
                [
                    r["id"],
                    r["split"],
                    r["prefix"],
                    r["turns"][0]["speaker"],
                    r["turns"][0]["text"],
                    "UNREVIEWED",
                ]
            )
    for name in ["LICENSE", "README.md"]:
        (ROOT / name).write_bytes((SOURCE / name).read_bytes())
    counts = dict(Counter(r["kind"] for r in manifest))
    save(
        "docs/semantic-perception/cycle-14-annotation-manifest.json",
        dict(
            records=manifest,
            source_files=source_hashes,
            packet_sha256=sha(packet),
            table_sha256=sha(ROOT / "review-table.csv"),
            license_sha256=sha(ROOT / "LICENSE"),
        ),
    )
    save(
        "docs/semantic-perception/cycle-14-annotation-status.json",
        dict(
            queued=counts,
            target=dict(standalone=200, sequence=100),
            reviewed=dict(standalone=0, sequence=0),
            shortfall=dict(
                standalone=max(0, 200 - counts.get("standalone", 0)),
                sequence=max(0, 100 - counts.get("sequence", 0)),
            ),
            independent_quality="BLOCKED_ANNOTATION",
            exclusions=dict(excluded),
            next_external_action="Provide independent blinded human review; held-out quality set needs two reviewers and preserved disagreement/adjudication. No reviewers contacted.",
            private_packet=str(packet),
            private_table=str(ROOT / "review-table.csv"),
        ),
    )
    from perception.annotation_review import exchange_schema

    schema = exchange_schema()
    save("docs/semantic-perception/cycle-14-annotation-schema.json", schema)
    print(json.dumps(dict(records=len(rows), counts=counts, reviewed=0)))


if __name__ == "__main__":
    build()
