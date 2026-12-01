"""Fresh MASC packaging with source identities, annotation sets and sealed labels."""

import argparse
import bisect
import gzip
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from perception.contracts import UNKNOWN, digest

from .cycle3_corpus import bucket, normalized, shingles
from .cycle4_corpus import save, validate_observations

NS = "{http://www.xces.org/ns/GrAF/1.0/}"
XML_ID = "{http://www.w3.org/XML/1998/namespace}id"
LABEL_FIELDS = {
    "senses",
    "concept",
    "target",
    "unknown_kind",
    "annotations",
    "special_annotations",
}


def source_document(path):
    value = path.replace("\\", "/")
    if "/data/" in value:
        value = value.split("/data/", 1)[1]
    else:
        value = re.sub(r"^file:/[A-Za-z]:/", "", value)
        value = re.sub(r"^.*?/(?:OANC|MASC[^/]*)/", "", value, flags=re.I)
    return value.removesuffix(".anc").removesuffix(".txt").casefold()


def graph(raw):
    tree = ET.fromstring(raw)
    regions = {
        x.get(XML_ID): tuple(map(int, x.get("anchors").split()))
        for x in tree.findall(NS + "region")
    }
    nodes = {
        x.get(XML_ID): x.find(NS + "link").get("targets").split()
        for x in tree.findall(NS + "node")
        if x.find(NS + "link") is not None
    }
    return tree, regions, nodes


def parse_masc(path, wn):
    from nltk.corpus.reader.wordnet import WordNetError

    skipped, observations, agreement = Counter(), [], Counter()
    with zipfile.ZipFile(path) as archive:
        files = sorted(
            n
            for n in archive.namelist()
            if "/Full_set/" in n and n.endswith("-wn.xml") and not n.startswith("__")
        )
        for name in files:
            text = archive.read(name.replace("-wn.xml", ".txt")).decode("utf-8")
            sentences, regions, nodes = graph(
                archive.read(name.replace("-wn.xml", "-s.xml"))
            )
            spans = []
            for a in sentences.findall(NS + "a"):
                fields = {
                    f.get("name"): f.get("value")
                    for f in a.iter(NS + "f")
                    if f.get("value") is not None
                }
                linked = nodes.get(a.get("ref"), [])
                if (
                    len(linked) != 1
                    or not {"path", "orig-start", "orig-end"} <= fields.keys()
                ):
                    skipped["sentence_missing_source_offsets_or_single_region"] += 1
                    continue
                left, right = regions[linked[0]]
                spans.append((left, right, fields))
            spans.sort()
            starts = [s[0] for s in spans]
            words, regions, nodes = graph(archive.read(name))
            expression, pos = Path(name).parent.name.rsplit("-", 1)
            expression = {"familair": "familiar"}.get(expression, expression)
            for annotation in words.findall(NS + "a"):
                if annotation.get("label") != "WordNet":
                    continue
                linked = nodes.get(annotation.get("ref"), [])
                if len(linked) != 1:
                    skipped["discontinuous_target"] += 1
                    continue
                left, right = regions[linked[0]]
                index = bisect.bisect_right(starts, left) - 1
                if index < 0 or right > spans[index][1]:
                    skipped["target_outside_sentence"] += 1
                    continue
                sl, sr, fields = spans[index]
                sentence = text[sl:sr]
                if not 0 <= left - sl < right - sl <= len(sentence):
                    raise ValueError("Invalid MASC offset")
                surface = sentence[left - sl : right - sl].casefold()
                forms = wn._morphy(surface, "a" if pos == "j" else pos)
                if surface != expression and expression not in forms:
                    skipped["target_surface_disagrees_with_annotated_lemma"] += 1
                    continue
                if len(sentence.split()) > 100:
                    skipped["over_100_words"] += 1
                    continue
                annotations = []
                for f in annotation.iter(NS + "f"):
                    if not f.get("name", "").startswith("annotation"):
                        continue
                    data = {
                        q.get("name"): q.get("value")
                        for q in f.iter(NS + "f")
                        if q.get("value") is not None
                    }
                    if "sense" in data:
                        annotations.append(data)
                keys = sorted({a["sense"] for a in annotations if "%" in a["sense"]})
                special = sorted(
                    {a["sense"] for a in annotations if "%" not in a["sense"]}
                )
                senses = []
                unmapped = False
                for key in keys:
                    try:
                        senses.append(wn.lemma_from_key(key).synset().name())
                    except (KeyError, ValueError, WordNetError) as error:
                        skipped["unmapped_annotation:" + type(error).__name__] += 1
                        unmapped = True
                if unmapped:
                    skipped["row_with_unmapped_31_key"] += 1
                    continue
                if not senses and not (set(special) & {"U", "N"}):
                    skipped["only_wrong_pos_collocation_or_other_special"] += 1
                    continue
                document = source_document(fields["path"])
                original_start = int(fields["orig-start"])
                original_end = int(fields["orig-end"])
                # Different drive letters/rounds can point at exactly the same observation.
                identity = [
                    document,
                    original_start,
                    original_end,
                    left - sl,
                    right - sl,
                    expression,
                    pos,
                ]
                source_group = str(Path(document).parent)
                split = {
                    0: "development",
                    1: "development",
                    2: "calibration",
                    3: "calibration",
                }.get(bucket("cycle5:" + source_group, 10), "evaluation")
                observations.append(
                    dict(
                        id="masc:" + digest(identity),
                        context_id="masc-context:"
                        + digest([document, original_start, original_end]),
                        document="masc:" + document,
                        source="MASC/OANC",
                        source_group=source_group,
                        split=split,
                        text=sentence,
                        start=left - sl,
                        end=right - sl,
                        expression=expression,
                        pos=pos,
                        senses=sorted(set(senses)),
                        annotations=annotations,
                        special_annotations=special,
                    )
                )
                votes = [a["sense"] for a in annotations if "%" in a["sense"]]
                if len(votes) > 1:
                    agreement["multiply_annotated_observations"] += 1
                    agreement["annotator_pairs"] += len(votes) * (len(votes) - 1) // 2
                    agreement["agreeing_pairs"] += sum(
                        x == y for i, x in enumerate(votes) for y in votes[i + 1 :]
                    )
    return observations, dict(skipped), dict(agreement)


class ContextDeduplicator:
    def __init__(self):
        self.exact = set()
        self.index = defaultdict(set)
        self.sets = []

    def add(self, text, check=True):
        normalized_text = normalized(text)
        ss = shingles(normalized_text)
        if normalized_text in self.exact:
            return "exact"
        if check and ss:
            counts = Counter(i for s in ss for i in self.index[s])
            for i, overlap in counts.items():
                other = self.sets[i]
                if (
                    overlap >= 0.8 * max(len(ss), len(other))
                    and overlap / len(ss | other) >= 0.8
                ):
                    return "near"
        index = len(self.sets)
        self.sets.append(ss)
        self.exact.add(normalized_text)
        for s in ss:
            self.index[s].add(index)
        return None


def quarantine_source_conflicts(rows):
    contexts, identifiers = defaultdict(list), defaultdict(list)
    for row in rows:
        contexts[row["context_id"]].append(row)
        identifiers[row["id"]].append(row)
    invalid_contexts = {
        key
        for key, items in contexts.items()
        if len({digest([r["document"], r["text"]]) for r in items}) > 1
    }
    invalid_ids = {
        key
        for key, items in identifiers.items()
        if len(
            {
                digest(
                    [
                        r[k]
                        for k in (
                            "document",
                            "text",
                            "start",
                            "end",
                            "expression",
                            "senses",
                        )
                    ]
                )
                for r in items
            }
        )
        > 1
    }
    kept = [
        r
        for r in rows
        if r["context_id"] not in invalid_contexts and r["id"] not in invalid_ids
    ]
    return kept, dict(
        conflicting_context_ids=sorted(invalid_contexts),
        conflicting_observation_ids=sorted(invalid_ids),
        excluded_mentions=len(rows) - len(kept),
        policy="Quarantine every version; no winner or label overwrite",
    )


def build(root, old_root):
    import nltk
    from nltk.corpus import wordnet as wn

    root, old_root = Path(root), Path(old_root)
    lock = json.loads(
        Path("docs/semantic-perception/cycle-5-source-lock.json").read_text()
    )
    path = root / "sources/masc_wordsense.zip"
    if hashlib.sha256(path.read_bytes()).hexdigest() != lock["masc"]["sha256"]:
        raise ValueError("MASC archive checksum mismatch")
    nltk.data.path.insert(0, str((old_root / "sources").resolve()))
    wn.ensure_loaded()
    fresh, skipped, agreement = parse_masc(path, wn)
    fresh, quarantine = quarantine_source_conflicts(fresh)
    save(root / "source-conflicts.json", quarantine)
    prior = [json.loads(line) for line in (old_root / "rows.jsonl").open()]
    inventory = json.loads((old_root / "inventory.json").read_text())
    concepts = {x["id"] for x in inventory}
    aliases = {a.casefold() for x in inventory for a in x["aliases"]}
    train = []
    for i, r in enumerate(prior):
        if r["split"] == "train":
            train.append(r | dict(prior_index=i))
    trained = {r["expression"] for r in train}
    dedup = ContextDeduplicator()
    for r in prior + inventory:
        dedup.add(r["text"], check=False)
    # Earlier cycles may include contexts outside Cycle 4; exclude all prior inspected rows.
    for older in [Path(".semantic/cycle-3/rows.jsonl")]:
        if older.exists():
            for line in older.open():
                dedup.add(json.loads(line)["text"], check=False)
    groups = defaultdict(list)
    for row in fresh:
        groups[row["context_id"]].append(row)
    kept = []
    counts = Counter(skipped)
    seen = {}
    for context_id in sorted(groups):
        items = groups[context_id]
        if len({r["text"] for r in items}) != 1:
            raise ValueError("Source context identity collision")
        reason = dedup.add(items[0]["text"])
        if reason:
            counts["deduplicated_context_" + reason] += 1
            continue
        for row in items:
            gold = sorted(set(row["senses"]) & concepts)
            row["target"] = gold[0] if gold else UNKNOWN
            row["concept"] = row["senses"][0] if row["senses"] else UNKNOWN
            row["unknown_kind"] = (
                "known"
                if gold
                else "unresolved"
                if "U" in row["special_annotations"]
                else "aliased_unknown"
                if row["expression"] in aliases
                else "novel_expression"
                if row["expression"] not in trained
                else "empty_alias_unknown"
            )
            old = seen.get(row["id"])
            if old:
                if any(
                    old[k] != row[k]
                    for k in (
                        "text",
                        "start",
                        "end",
                        "document",
                        "expression",
                        "senses",
                    )
                ):
                    raise ValueError("Conflicting immutable MASC observation")
                counts["duplicate_annotation_record"] += 1
                continue
            seen[row["id"]] = row
            kept.append(row)
    capped = []
    for split, n in [
        ("development", 2400),
        ("calibration", 2400),
        ("evaluation", 5000),
    ]:
        pool = sorted(
            [r for r in kept if r["split"] == split],
            key=lambda r: digest(["cycle5-sample", r["id"]]),
        )
        capped.extend(pool[:n])
        counts[split + "_eligible_before_cap"] = len(pool)
    rows = train + capped
    validate_observations(rows)
    for grouping in ["document", "source_group"]:
        sets = {
            s: {r[grouping] for r in capped if r["split"] == s}
            for s in ["development", "calibration", "evaluation"]
        }
        assert not any(sets[a] & sets[b] for a in sets for b in sets if a < b)
    labels = {
        r["id"]: {k: v for k, v in r.items() if k in LABEL_FIELDS}
        for r in capped
        if r["split"] == "evaluation"
    }
    serial = [
        {
            k: v
            for k, v in r.items()
            if not (r["split"] == "evaluation" and k in LABEL_FIELDS)
        }
        for r in rows
    ]
    assert set(labels) == {r["id"] for r in serial if r["split"] == "evaluation"}
    (root / "rows.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in serial)
    )
    save(root / "inventory.json", inventory)
    save(root / "sealed-final-labels.json", labels)
    manifest = [
        {k: v for k, v in r.items() if k not in {"text", "annotations"}}
        | dict(text_sha256=digest(r["text"]))
        for r in serial
    ]
    (root / "manifest.json.gz").write_bytes(
        gzip.compress(json.dumps(manifest, ensure_ascii=False).encode(), mtime=0)
    )
    coverage = {}
    for split in ["development", "calibration", "evaluation"]:
        subset = [r for r in capped if r["split"] == split]
        by_expression = defaultdict(set)
        for r in subset:
            if r["target"] != UNKNOWN:
                by_expression[r["expression"]].add(r["target"])
        coverage[split] = dict(
            n=len(subset),
            documents=len({r["document"] for r in subset}),
            source_groups=len({r["source_group"] for r in subset}),
            expressions=len({r["expression"] for r in subset}),
            ambiguous_expressions=sum(len(v) > 1 for v in by_expression.values()),
            multiword_mentions=sum(
                len(r["text"][r["start"] : r["end"]].split()) > 1 for r in subset
            ),
            strata=dict(Counter(r["unknown_kind"] for r in subset)),
        )
    report = dict(
        source_lock=lock,
        training_mentions=len(train),
        coverage=coverage,
        exclusions=dict(counts),
        quarantined_source_conflicts=quarantine,
        annotation_agreement=agreement,
        inventory_hash=digest(inventory),
        rows_sha256=hashlib.sha256((root / "rows.jsonl").read_bytes()).hexdigest(),
        sealed_label_hash=digest(labels),
        manifest_hash=hashlib.sha256(
            (root / "manifest.json.gz").read_bytes()
        ).hexdigest(),
        labels_sealed=True,
        source_group_rule="Normalized original source parent directory; not guaranteed independent author/domain",
        wordnet_mapping="Exact 3.1 lemma key into frozen 3.0; rows with any unmapped key excluded",
        prior_final_data_reused_as_fresh=False,
    )
    save(root / "corpus-summary.json", report)
    print(
        json.dumps(dict(coverage=coverage, exclusions=dict(counts)), indent=2),
        flush=True,
    )


def load(root, final=False):
    root = Path(root)
    rows = [json.loads(line) for line in (root / "rows.jsonl").open()]
    validate_observations(rows)
    inventory = json.loads((root / "inventory.json").read_text())
    if final:
        if (
            not (root / "selection-lock.json").exists()
            or not (root / "calibration-lock.json").exists()
        ):
            raise ValueError(
                "Commit selection and calibration locks before final labels"
            )
        labels = json.loads((root / "sealed-final-labels.json").read_text())
        ids = {r["id"] for r in rows if r["split"] == "evaluation"}
        if set(labels) != ids:
            raise ValueError("Final labels must exactly cover unique final IDs")
        rows = [r | labels[r["id"]] if r["id"] in ids else r for r in rows]
    return rows, inventory


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-5")
    p.add_argument("--old-root", default=".semantic/cycle-4")
    a = p.parse_args()
    build(a.root, a.old_root)
