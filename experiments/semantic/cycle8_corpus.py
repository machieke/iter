"""FEWS source/expression holdout with explicit dictionary scope and sealed labels."""

import argparse
import gzip
import hashlib
import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from perception.contracts import UNKNOWN, digest

from .cycle3_corpus import normalized, shingles
from .cycle4_corpus import save

CAPS = {"train": 2000, "calibration": 1000, "development": 1000, "final": 8000}


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def allocation(kind, value):
    b = int(digest(["cycle8-v1", kind, value]), 16) % 100
    return (
        "train"
        if b < 20
        else "calibration" if b < 35 else "development" if b < 50 else "final"
    )


def marked_text(value):
    text = ""
    spans = []
    position = 0
    for match in re.finditer(r"<WSD>(.*?)</WSD>", value):
        text += value[position : match.start()]
        start = len(text)
        text += match[1]
        spans.append((start, len(text)))
        position = match.end()
    text += value[position:]
    if not spans or "<WSD>" in text or "</WSD>" in text:
        raise ValueError("Unbalanced or empty occurrence markers")
    return text, spans


def attribution(value):
    chunks = value.split(";")
    fields = {}
    key = None
    for chunk in chunks:
        match = re.fullmatch(r"\s*([\w-]+)=(.*)", chunk)
        if match:
            key = match[1].casefold()
            fields[key] = match[2]
        elif key:
            fields[key] += " " + chunk
    title = fields.get("title") or fields.get("magazine") or fields.get("journal")
    if title:
        return normalized(fields.get("author", "") + " " + title)
    if value.strip().startswith("RQ:"):
        return normalized(value.split(";")[0])
    return None


def senses(path):
    result = {}
    for block in Path(path).read_text().split("\n\n"):
        fields = {}
        for line in block.splitlines():
            if ":\t" in line:
                key, value = line.split(":\t", 1)
                fields[key] = value
        if fields.get("sense_id") and fields.get("gloss") and fields.get("word"):
            identifier = "fews:" + fields["sense_id"]
            if identifier in result:
                raise ValueError("Duplicate dictionary sense identity")
            result[identifier] = dict(
                id=identifier,
                concept=identifier,
                aliases=[fields["word"].replace("_", " ").casefold()],
                definition=fields["gloss"],
                source_sense=fields["sense_id"],
                source="FEWS Wiktionary 2020-01-01",
            )
    return result


class NearIndex:
    def __init__(self):
        self.exact = set()
        self.index = defaultdict(list)
        self.sets = []

    def match(self, text):
        if normalized(text) in self.exact:
            return "exact"
        current = shingles(text)
        possible = {i for s in current for i in self.index.get(s, ())}
        for i in possible:
            other = self.sets[i]
            if min(len(current), len(other)) / max(len(current), len(other)) < 0.8:
                continue
            if len(current & other) / len(current | other) >= 0.8:
                return "near"
        return None

    def add(self, text):
        key = normalized(text)
        if not key or key in self.exact:
            return
        self.exact.add(key)
        current = shingles(text)
        for s in current:
            self.index[s].append(len(self.sets))
        self.sets.append(current)


def previous_contexts():
    for cycle in (3, 4, 5, 6, 7):
        root = Path(f".semantic/cycle-{cycle}")
        path = root / "rows.jsonl"
        if path.exists():
            for line in path.open():
                row = json.loads(line)
                yield row["text"]
        path = root / "inventory.json"
        if path.exists():
            for row in json.loads(path.read_text()):
                yield row.get("text", row.get("definition", ""))
    path = Path(".semantic/cycle-4/wic-rows.json")
    if path.exists():
        rows = json.loads(path.read_text())
        if isinstance(rows, dict):
            rows = rows.get("rows", [])
        for row in rows:
            for field in ("text", "text1", "text2", "sentence1", "sentence2"):
                if field in row:
                    yield row[field]


def build(root):
    root = Path(root)
    source = root / "sources/fews"
    excluded = Counter()
    dictionary = senses(source / "senses.txt")
    expected = "fed1f65f458cb58b9fae8107b50eee349146a911f1322b4cba74c47c52aebc08"
    assert sha(root / "sources/fews.zip") == expected
    inspected = set()
    for path, limit in [
        (source / "raw/quotations.txt", 16),
        (source / "train/train.txt", 9),
    ]:
        for line in path.read_text().splitlines()[:limit]:
            inspected.add(normalized(marked_text(line.split("\t")[0])[0]))
    raw = defaultdict(set)
    for line in (source / "raw/quotations.txt").open():
        fields = line.rstrip("\n").split("\t")
        if len(fields) != 3:
            excluded["malformed_raw_metadata"] += 1
            continue
        group = attribution(fields[2])
        if group:
            raw[(fields[0], fields[1])].add(group)
    previous = [
        json.loads(line)
        for cycle in (6, 7)
        for line in Path(f".semantic/cycle-{cycle}/rows.jsonl").open()
    ]
    prior_sources = {r["source_group"] for r in previous}
    prior_expressions = {r["expression"] for r in previous}
    observed = {}
    conflicts = []
    for path in sorted(
        [
            source / "train/train.txt",
            *source.glob("dev/*.txt"),
            *source.glob("test/*.txt"),
        ]
    ):
        for number, line in enumerate(path.open()):
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 2:
                excluded["malformed_example"] += 1
                continue
            marked, label = fields
            concept = "fews:" + label
            if concept not in dictionary:
                excluded["missing_dictionary_sense"] += 1
                continue
            groups = raw.get((marked, label), set())
            if len(groups) != 1:
                excluded["missing_or_conflicting_source_attribution"] += 1
                continue
            group = next(iter(groups))
            text, spans = marked_text(marked)
            if normalized(text) in inspected:
                excluded["inspected_context"] += 1
                continue
            expression = dictionary[concept]["aliases"][0]
            if (
                "fews-document:" + digest(group)
            ) in prior_sources or expression in prior_expressions:
                excluded["prior_cycle6_or_7_source_or_expression"] += 1
                continue
            split = allocation("document", group)
            if split != allocation("expression", expression):
                excluded["source_expression_partition_disagreement"] += 1
                continue
            for start, end in spans:
                identity = [
                    "cycle8-fews",
                    group,
                    normalized(text),
                    start,
                    end,
                    expression,
                ]
                identifier = "fews-observation:" + digest(identity)
                row = dict(
                    id=identifier,
                    text=text,
                    start=start,
                    end=end,
                    surface=text[start:end],
                    expression=expression,
                    document="fews-document:" + digest(group),
                    source_group="fews-document:" + digest(group),
                    split=split,
                    source="FEWS",
                    senses=[concept],
                    original_memberships=[
                        str(path.relative_to(source)) + ":" + str(number)
                    ],
                    context_hash=digest(normalized(text)),
                    offset_convention="half-open Unicode code points",
                )
                if identifier in observed:
                    previous = observed[identifier]
                    if previous["text"] != text:
                        conflicts.append(identifier)
                        continue
                    previous["senses"] = sorted(set(previous["senses"] + [concept]))
                    previous["original_memberships"] += row["original_memberships"]
                else:
                    observed[identifier] = row
    for key in set(conflicts):
        observed.pop(key, None)
    prior = NearIndex()
    for text in previous_contexts():
        prior.add(text)
    # Definitions are exposure, not held-out observations. Exclude exact/near copies.
    for p in dictionary.values():
        prior.add(p["definition"])
    print(
        "SOURCE",
        len(dictionary),
        "senses;",
        len(observed),
        "partitioned observations;",
        len(prior.exact),
        "prior contexts",
        flush=True,
    )
    grouped = defaultdict(list)
    for row in observed.values():
        grouped[row["context_hash"]].append(row)
    accepted = []
    for key, rows in sorted(grouped.items()):
        reason = prior.match(rows[0]["text"])
        if reason:
            excluded["duplicate_" + reason] += len(rows)
            continue
        if len({r["split"] for r in rows}) != 1:
            excluded["context_split_collision"] += len(rows)
            continue
        prior.add(rows[0]["text"])
        accepted.extend(rows)
    rows = []
    for split, cap in CAPS.items():
        population = sorted(
            (r for r in accepted if r["split"] == split), key=lambda r: digest(r["id"])
        )
        rows += population[:cap]
        excluded["over_cap_" + split] = max(0, len(population) - cap)
    expressions = {r["expression"] for r in rows}
    dictionary_values = sorted(dictionary.values(), key=lambda p: digest(p["id"]))
    selected = [p for p in dictionary_values if p["aliases"][0] in expressions]
    selected += [p for p in dictionary_values if p["aliases"][0] not in expressions][
        :1000
    ]
    withheld = {
        p["id"]
        for p in selected
        if int(digest(["cycle8-sense-withheld", p["id"]]), 16) % 5 == 0
        or int(digest(["cycle8-alias-withheld", p["aliases"][0]]), 16) % 20 == 0
    }
    inventory = []
    for p in selected:
        if p["id"] in withheld:
            continue
        alias = p["aliases"][0]
        p = {**p, "text": alias + ": " + p["definition"], "start": 0, "end": len(alias)}
        inventory.append(p)
    inventory.sort(key=lambda p: p["id"])
    concepts = {p["id"] for p in inventory}
    aliases = defaultdict(list)
    for p in inventory:
        for alias in p["aliases"]:
            aliases[alias].append(p["id"])
    final = {}
    coverage = {}
    labels = []
    for r in rows:
        r["candidates"] = aliases.get(r["expression"], [])
        known = sorted(set(r["senses"]) & concepts)
        r["unknown_kind"] = (
            "known" if known else "aliased" if r["candidates"] else "empty_alias"
        )
        r["gold"] = known or [UNKNOWN]
        labels.append(
            {
                k: r[k]
                for k in (
                    "id",
                    "split",
                    "expression",
                    "document",
                    "senses",
                    "gold",
                    "unknown_kind",
                )
            }
        )
        if r["split"] == "final":
            final[r["id"]] = {k: r.pop(k) for k in ("senses", "gold", "unknown_kind")}
    for split in CAPS:
        subset = [r for r in rows if r["split"] == split]
        gold = [r for r in labels if r["split"] == split]
        by_expression = defaultdict(set)
        for r in gold:
            by_expression[r["expression"]].update(c for c in r["gold"] if c != UNKNOWN)
        coverage[split] = dict(
            observations=len(subset),
            expressions=len(by_expression),
            documents=len({r["document"] for r in subset}),
            ambiguous_expressions=sum(len(v) >= 2 for v in by_expression.values()),
            multiword_mentions=sum(len(r["surface"].split()) > 1 for r in subset),
            strata=dict(Counter(r["unknown_kind"] for r in gold)),
            unresolved_contexts=0,
        )
    validate(rows)
    (root / "rows.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows)
    )
    save(root / "inventory.json", inventory)
    save(root / "sealed-final-labels.json", final)
    manifest = [
        {
            k: v
            for k, v in r.items()
            if k
            not in {"text", "surface", "candidates", "senses", "gold", "unknown_kind"}
        }
        for r in rows
    ]
    (root / "manifest.json.gz").write_bytes(
        gzip.compress(json.dumps(manifest, sort_keys=True).encode(), mtime=0)
    )
    summary = dict(
        coverage=coverage,
        exclusions=dict(excluded),
        inventory=len(inventory),
        scoped_dictionary_before_withholding=len(selected),
        withheld_senses=len(withheld),
        source_archive_sha256=expected,
        rows_sha256=sha(root / "rows.jsonl"),
        inventory_sha256=sha(root / "inventory.json"),
        sealed_labels_sha256=sha(root / "sealed-final-labels.json"),
        manifest_sha256=sha(root / "manifest.json.gz"),
        conflicting_ids=sorted(set(conflicts)),
        inspected_context_hashes=sorted(digest(x) for x in inspected),
        source="Cycle 8 fresh FEWS source/expression repartition; not official leaderboard split",
        source_group="Normalized structured author/title or RQ work proxy, page/chapter excluded",
        limitations=[
            "Unstructured citations excluded",
            "Title variants/editions may share a source despite differing normalized keys",
            "No genuinely unresolved gold",
            "No independent human review",
            "Pretraining exposure unknown",
        ],
        hash_withholding_not_natural_unknown_prevalence=True,
    )
    (root / "sealed-final-labels.json").chmod(0o000)
    save(root / "corpus-summary.json", summary)
    print(json.dumps(summary), flush=True)


def validate(rows):
    assert len({r["id"] for r in rows}) == len(rows)
    groups = {key: {} for key in ("document", "expression", "context_hash")}
    for row in rows:
        assert (
            row["text"][row["start"] : row["end"]] == row["surface"]
            and row["start"] < row["end"]
        )
        for key, seen in groups.items():
            assert row[key] not in seen or seen[row[key]] == row["split"], key
            seen[row[key]] = row["split"]


def load(root, final=False):
    root = Path(root)
    summary = json.loads((root / "corpus-summary.json").read_text())
    for name, key in [
        ("rows.jsonl", "rows_sha256"),
        ("inventory.json", "inventory_sha256"),
    ]:
        if sha(root / name) != summary[key]:
            raise ValueError("Frozen data checksum mismatch")
    rows = [json.loads(line) for line in (root / "rows.jsonl").open()]
    inventory = json.loads((root / "inventory.json").read_text())
    validate(rows)
    if final:
        from .cycle8_lock import verify_final_locks

        verify_final_locks(root)
        for name in ("selection-lock", "calibration-lock"):
            relative = "docs/semantic-perception/cycle-8-" + name + ".json"
            if (
                subprocess.check_output(["git", "show", "HEAD:" + relative])
                != (root / (name + ".json")).read_bytes()
            ):
                raise ValueError("Final scoring requires committed exact locks")
        if sha(root / "sealed-final-labels.json") != summary["sealed_labels_sha256"]:
            raise ValueError("Final label checksum mismatch")
        labels = json.loads((root / "sealed-final-labels.json").read_text())
        if set(labels) != {r["id"] for r in rows if r["split"] == "final"}:
            raise ValueError("Final label-key coverage mismatch")
        for row in rows:
            if row["split"] == "final":
                row.update(labels[row["id"]])
    elif any(
        "gold" in r or "senses" in r or "unknown_kind" in r
        for r in rows
        if r["split"] == "final"
    ):
        raise ValueError("Unsealed final labels in selection inputs")
    return rows, inventory


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-8")
    build(p.parse_args().root)
