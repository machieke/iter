"""Sealed natural MultiWOZ state revision, with matched full-prefix reconstruction."""

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from perception.contracts import UNKNOWN, digest
from perception.evidence import EvidencePacket
from perception.indexed_ledger import IndexedEvidenceLedger
from perception.memory import WorkingMemory

from .cycle3_corpus import bucket
from .cycle4_corpus import save

DOMAIN = {
    "restaurant": r"restaurant|dine|dinner|lunch|food|eat",
    "hotel": r"hotel|guesthouse|guest house|stay|accommodation",
    "train": r"train|rail",
    "taxi": r"taxi|cab",
    "attraction": r"attraction|museum|entertainment|visit",
    "hospital": r"hospital|department",
    "police": r"police",
    "bus": r"bus",
}
NEGATION = re.compile(r"\b(?:not|never|no longer|without)\s+(?:a |an |the )?$", re.I)
COPY = re.compile(
    r"\bsame (area|day|price range|time|number of people) as (?:the )?(hotel|restaurant|train|attraction)",
    re.I,
)


def source(root):
    base = Path(root) / "sources/multiwoz/data/MultiWOZ_2.2"
    groups = defaultdict(list)
    for split in ("train", "dev", "test"):
        for path in sorted((base / split).glob("dialogues_*.json")):
            for d in json.loads(path.read_text()):
                group = (
                    (
                        "calibration"
                        if bucket("cycle5:" + d["dialogue_id"], 5) == 0
                        else "train"
                    )
                    if split == "train"
                    else "development"
                    if split == "dev"
                    else "evaluation"
                )
                groups[group].append(d)
    return base, groups


def pack(dialogue):
    turns = []
    labels = {}
    previous = {}
    corrections = 0
    did = "multiwoz:" + dialogue["dialogue_id"]
    for turn in dialogue["turns"]:
        identifier = did + ":" + turn["turn_id"]
        turns.append(
            dict(
                id=identifier,
                turn_id=turn["turn_id"],
                speaker=turn["speaker"],
                text=turn["utterance"],
            )
        )
        if turn["speaker"] != "USER":
            continue
        state = {
            k: sorted(set(v))
            for f in turn["frames"]
            for k, v in f.get("state", {}).get("slot_values", {}).items()
            if v
        }
        slots = [
            dict(s, source_annotation=True)
            for f in turn["frames"]
            for s in f.get("slots", [])
        ]
        changed = {
            k: dict(before=previous[k], after=v)
            for k, v in state.items()
            if k in previous and set(previous[k]) != set(v)
        }
        corrections += len(changed)
        labels[identifier] = dict(
            state=state,
            slots=slots,
            corrections=changed,
            deleted_slots=sorted(set(previous) - set(state)),
            derived_changes=True,
        )
        previous = state
    return dict(id=did, turns=turns), labels, corrections


def prepare(root):
    root = Path(root)
    base, groups = source(root)
    selected = {
        k: sorted(v, key=lambda d: digest(d["dialogue_id"]))[
            : 600 if k == "train" else 200
        ]
        for k, v in groups.items()
    }
    corpus = {}
    sealed = {}
    coverage = {}
    seen = set()
    manifest = []
    for split, values in selected.items():
        corpus[split] = []
        count = 0
        slots = 0
        copyfrom = 0
        for raw in values:
            row, labels, corrections = pack(raw)
            if row["id"] in seen:
                raise ValueError("Dialogue split identity collision")
            seen.add(row["id"])
            count += corrections
            slots += sum("start" in s for v in labels.values() for s in v["slots"])
            copyfrom += sum(
                "copy_from" in s for v in labels.values() for s in v["slots"]
            )
            manifest.append(
                dict(
                    id=row["id"],
                    split=split,
                    text_hash=digest(row),
                    turns=len(row["turns"]),
                )
            )
            if split == "evaluation":
                sealed.update(labels)
            else:
                row["labels"] = labels
            corpus[split].append(row)
        coverage[split] = dict(
            dialogues=len(values),
            correction_events=count,
            source_character_spans=slots,
            source_copy_from=copyfrom,
            natural=True,
        )
    save(root / "dialogue-corpus.json", corpus)
    save(root / "dialogue-sealed-labels.json", sealed)
    save(
        root / "dialogue-manifest.json",
        dict(
            coverage=coverage,
            rows=manifest,
            hash=digest(corpus),
            sealed_hash=digest(sealed),
            annotation_notes="Source spans and copy_from gold; set changes/retraction links derived. No second human annotator; no invented agreement.",
        ),
    )
    # Freeze lexical parser from training annotations and the published schema.
    lexicon = defaultdict(Counter)
    for service in json.loads((base / "schema.json").read_text()):
        for slot in service["slots"]:
            for value in slot.get("possible_values", []):
                if value not in {"dontcare", "none", "?"}:
                    lexicon[value.casefold()][(slot["name"], value.casefold())] += 1
    for d in corpus["train"]:
        for t in d["turns"]:
            for item in d.get("labels", {}).get(t["id"], {}).get("slots", []):
                if (
                    "start" in item
                    and "value" in item
                    and isinstance(item["value"], str)
                ):
                    surface = t["text"][
                        item["start"] : item["exclusive_end"]
                    ].casefold()
                    if surface:
                        lexicon[surface][(item["slot"], item["value"].casefold())] += 1
    entries = [
        dict(surface=surface, slot=slot, value=value, support=count)
        for surface, counts in lexicon.items()
        for (slot, value), count in counts.items()
    ]
    parser = dict(
        entries=sorted(
            entries,
            key=lambda x: (-len(x["surface"]), x["surface"], x["slot"], x["value"]),
        ),
        domains=DOMAIN,
        version="train-schema-literal-parser-v1",
        training_dialogues=[d["id"] for d in corpus["train"]],
        snapshot="Reconstruct from the same complete user-turn prefix; no context-window advantage",
        scopes="Local preceding negation heuristic; modality is attributed metadata",
        final_labels_opened=False,
    )
    save(root / "dialogue-parser.json", parser)
    print(json.dumps(coverage), flush=True)


class Parser:
    def __init__(self, specification):
        self.spec = specification
        self.patterns = [
            (re.compile(r"(?<!\w)" + re.escape(e["surface"]) + r"(?!\w)", re.I), e)
            for e in specification["entries"]
        ]

    def update(self, text, state, domain):
        explicit = []
        for name, pattern in DOMAIN.items():
            explicit.extend(
                (m.start(), name)
                for m in re.finditer(r"\b(?:" + pattern + r")\b", text, re.I)
            )
        if explicit:
            domain = min(explicit)[1]
        events = []
        occupied = set()
        for pattern, entry in self.patterns:
            if entry["slot"].split("-", 1)[0] != domain:
                continue
            for m in pattern.finditer(text):
                if NEGATION.search(text[max(0, m.start() - 24) : m.start()]):
                    continue
                key = (entry["slot"], m.start(), m.end())
                if key in occupied:
                    continue
                occupied.add(key)
                events.append(
                    dict(
                        slot=entry["slot"],
                        value=entry["value"],
                        start=m.start(),
                        end=m.end(),
                        kind="literal",
                    )
                )
        events.sort(key=lambda e: (e["start"], e["end"], e["slot"]))
        for match in COPY.finditer(text):
            field = {"price range": "pricerange", "number of people": "bookpeople"}.get(
                match[1].casefold(), match[1].casefold()
            )
            origin = match[2].casefold() + "-" + field
            target = domain + "-" + field if domain else ""
            if origin in state and target:
                events.append(
                    dict(
                        slot=target,
                        value=state[origin],
                        start=match.start(),
                        end=match.end(),
                        kind="copy_from",
                        copy_from=origin,
                    )
                )
        new = dict(state)
        for event in events:
            new[event["slot"]] = event["value"]
        return new, domain, events


def lock(root):
    root = Path(root)
    corpus = json.loads((root / "dialogue-corpus.json").read_text())
    spec = json.loads((root / "dialogue-parser.json").read_text())
    parser = Parser(spec)
    correct = total = 0
    for dialogue in corpus["calibration"]:
        state = {}
        domain = None
        for turn in dialogue["turns"]:
            if turn["speaker"] != "USER":
                continue
            state, domain, events = parser.update(turn["text"], state, domain)
            gold = dialogue["labels"][turn["id"]]["state"]
            for event in events:
                correct += int(event["value"] in gold.get(event["slot"], []))
                total += 1
    probability = (correct + 1) / (total + 2)
    value = dict(
        parser_hash=digest(spec),
        corpus_hash=digest(corpus),
        calibration_events=total,
        calibration_correct=correct,
        smoothed_event_precision=probability,
        final_labels_opened=False,
        methods=[
            "full-prefix-snapshot",
            "automatic-incremental",
            "gold-incremental",
            "hybrid-full-prefix-fallback",
        ],
        primary_comparison="automatic-incremental minus full-prefix-snapshot on changed nonempty gold slot sets",
        source="MultiWOZ 2.2 official test; first 200 dialogue hashes",
        multiplicity_family=3,
        likelihood_usage="One pooled event precision; descriptive calibration only, not conditional correctness",
    )
    value["calibration_id"] = "dialogue-calibration:" + digest(value)
    save(root / "dialogue-selection-lock.json", value)
    print(json.dumps(value), flush=True)


class Tracker:
    def __init__(self, dialogue_id, parser, calibration, oracle=False):
        self.id, self.parser, self.calibration = dialogue_id, parser, calibration
        self.oracle = oracle
        self.state, self.domain = {}, None
        self.last_packet, self.value_sets = {}, defaultdict(set)
        self.memory = WorkingMemory()
        self.ledger = IndexedEvidenceLedger(
            self.memory, [calibration["calibration_id"]]
        )
        self.max_drift = 0.0
        self.seen_turns = {}
        self.last_turn = -1

    def apply_events(self, turn, events):
        for event in events:
            slot = event["slot"]
            span = self.id + ":" + slot
            values = event.get("values", [event.get("value")])
            values = [v for v in values if v is not None]
            self.value_sets[slot].update(values)
            candidates = sorted(self.value_sets[slot])
            p = 0.999 if self.oracle else self.calibration["smoothed_event_precision"]
            likelihoods = {
                v: (p / max(len(values), 1) if v in values else 0.0001)
                for v in candidates
            }
            likelihoods[UNKNOWN] = (1 - p) if values else 1.0
            packet = EvidencePacket(
                span,
                [turn["id"]],
                self.id + ":USER",
                turn["turn_id"],
                likelihoods,
                self.calibration["calibration_id"],
                self.id + ":USER",
                kind="snapshot",
                polarity="positive",
                modality="qualified"
                if re.search(r"\b(may|might|could|possibly)\b", turn["text"], re.I)
                else "asserted",
                scope=dict(
                    start=event.get("start"),
                    end=event.get("end"),
                    automatic=not self.oracle,
                ),
                coreference_hypotheses=[dict(copy_from=event["copy_from"])]
                if "copy_from" in event
                else [],
                retracts=[self.last_packet[slot]] if slot in self.last_packet else [],
            )
            self.ledger.apply(packet, candidates)
            self.last_packet[slot] = packet.packet_id
            before = [h.probability for h in self.memory.hypotheses[span]]
            self.ledger.apply(packet, candidates)
            self.max_drift = max(
                self.max_drift,
                max(
                    abs(a - h.probability)
                    for a, h in zip(before, self.memory.hypotheses[span])
                ),
            )
            winner = max(
                self.memory.hypotheses[span], key=lambda h: h.probability
            ).candidate_concept_id
            if winner == UNKNOWN:
                self.state.pop(slot, None)
            else:
                self.state[slot] = winner

    def update(self, turn):
        key = digest(turn)
        if turn["id"] in self.seen_turns:
            if self.seen_turns[turn["id"]] != key:
                raise ValueError("Dialogue observation IDs are immutable")
            return []
        if int(turn["turn_id"]) <= self.last_turn:
            raise ValueError(
                "Out-of-order unseen turn requires explicit reordering before state mutation"
            )
        _, self.domain, events = self.parser.update(
            turn["text"], self.state, self.domain
        )
        self.apply_events(turn, events)
        self.seen_turns[turn["id"]] = key
        self.last_turn = int(turn["turn_id"])
        return events

    def snapshot(self):
        return dict(
            schema_version=1,
            id=self.id,
            oracle=self.oracle,
            state=self.state,
            domain=self.domain,
            last_packet=self.last_packet,
            value_sets={k: sorted(v) for k, v in self.value_sets.items()},
            seen_turns=self.seen_turns,
            last_turn=self.last_turn,
            memory=self.memory.snapshot(),
            ledger=self.ledger.snapshot(),
            parser_hash=digest(self.parser.spec),
            calibration_id=self.calibration["calibration_id"],
        )

    @classmethod
    def restore(cls, parser, calibration, state):
        if (
            state["schema_version"] != 1
            or state["parser_hash"] != digest(parser.spec)
            or state["calibration_id"] != calibration["calibration_id"]
        ):
            raise ValueError("Tracker snapshot contract mismatch")
        result = cls(state["id"], parser, calibration, state["oracle"])
        result.memory = WorkingMemory.restore(state["memory"])
        result.ledger = IndexedEvidenceLedger.restore(result.memory, state["ledger"])
        result.state = dict(state["state"])
        result.domain = state["domain"]
        result.last_packet = dict(state["last_packet"])
        result.value_sets = defaultdict(
            set, {k: set(v) for k, v in state["value_sets"].items()}
        )
        result.seen_turns = dict(state["seen_turns"])
        result.last_turn = state["last_turn"]
        return result


def evaluate(root):
    root = Path(root)
    lock = json.loads((root / "dialogue-selection-lock.json").read_text())
    spec = json.loads((root / "dialogue-parser.json").read_text())
    corpus = json.loads((root / "dialogue-corpus.json").read_text())
    if digest(spec) != lock["parser_hash"] or digest(corpus) != lock["corpus_hash"]:
        raise ValueError("Dialogue lock mismatch")
    labels = json.loads((root / "dialogue-sealed-labels.json").read_text())
    ids = {
        t["id"]
        for d in corpus["evaluation"]
        for t in d["turns"]
        if t["speaker"] == "USER"
    }
    if set(labels) != ids:
        raise ValueError("Final dialogue labels do not exactly cover turn IDs")
    parser = Parser(spec)
    reports = []
    extraction = Counter()
    times = defaultdict(list)
    max_drift = 0.0
    state_divergence = 0
    correction_delays = []
    censored_corrections = 0
    mid_dialogue_restarts = 0
    for dialogue in corpus["evaluation"]:
        tracker = Tracker(dialogue["id"], parser, lock)
        gold_tracker = Tracker(dialogue["id"], parser, lock, oracle=True)
        memory, ledger = tracker.memory, tracker.ledger
        prefix = []
        previous_gold = {}
        previous_automatic = {}
        pending = {}
        turn_reports = []
        for turn in dialogue["turns"]:
            if turn["speaker"] != "USER":
                continue
            prefix.append(turn)
            gold = labels[turn["id"]]
            start = time.perf_counter()
            events = tracker.update(turn)
            state = tracker.state
            max_drift = max(max_drift, tracker.max_drift)
            times["incremental"].append(time.perf_counter() - start)
            start = time.perf_counter()
            rebuilt = Tracker(dialogue["id"], parser, lock)
            for previous in prefix:
                rebuilt.update(previous)
            snapshot = rebuilt.state
            times["snapshot"].append(time.perf_counter() - start)
            state_divergence += int(snapshot != state)
            predicted_changes = {
                e["slot"]
                for e in events
                if e["slot"] in previous_automatic
                and previous_automatic[e["slot"]] != state.get(e["slot"])
            }
            gold_changes = set(gold["corrections"])
            extraction["predicted_corrections"] += len(predicted_changes)
            extraction["gold_corrections"] += len(gold_changes)
            extraction["true_positive_corrections"] += len(
                predicted_changes & gold_changes
            )
            for slot, item in gold["corrections"].items():
                if slot in pending:
                    censored_corrections += 1
                pending[slot] = (len(prefix), item["after"])
            for slot, (began, acceptable) in list(pending.items()):
                if state.get(slot) in acceptable:
                    correction_delays.append(len(prefix) - began)
                    del pending[slot]
            previous_automatic = dict(state)
            # Exact source span/coreference evaluation, separate from slot-state accuracy.
            predicted = {
                (e["slot"], e["start"], e["end"])
                for e in events
                if e["kind"] == "literal"
            }
            annotated = {
                (e["slot"], e["start"], e["exclusive_end"])
                for e in gold["slots"]
                if "start" in e
            }
            extraction["predicted_spans"] += len(predicted)
            extraction["gold_spans"] += len(annotated)
            extraction["true_positive_spans"] += len(predicted & annotated)
            pred_copy = {
                (e["slot"], e["copy_from"]) for e in events if "copy_from" in e
            }
            gold_copy = {
                (e["slot"], e["copy_from"]) for e in gold["slots"] if "copy_from" in e
            }
            extraction["predicted_coreferences"] += len(pred_copy)
            extraction["gold_coreferences"] += len(gold_copy)
            extraction["true_positive_coreferences"] += len(pred_copy & gold_copy)
            gold_events = [
                dict(slot=k, values=v)
                for k, v in gold["state"].items()
                if previous_gold.get(k) != v
            ]
            gold_events += [
                dict(slot=k, values=[]) for k in set(previous_gold) - set(gold["state"])
            ]
            gold_tracker.apply_events(turn, gold_events)
            previous_gold = gold["state"]
            changes = gold["corrections"]
            keys = gold["state"]
            turn_reports.append(
                dict(
                    id=turn["id"],
                    slots=len(keys),
                    correct=sum(state.get(k) in v for k, v in keys.items()),
                    correction_events=len(changes),
                    incremental_corrections=sum(
                        state.get(k) in v["after"] for k, v in changes.items()
                    ),
                    snapshot_corrections=sum(
                        snapshot.get(k) in v["after"] for k, v in changes.items()
                    ),
                    gold_oracle_corrections=sum(
                        gold_tracker.state.get(k) in v["after"]
                        for k, v in changes.items()
                    ),
                    automatic_events=len(events),
                    deletion_events=len(gold["deleted_slots"]),
                    unsupported_deletion_events=len(gold["deleted_slots"]),
                )
            )
            if len(prefix) % 3 == 0:
                before = {
                    s: [h.probability for h in hs]
                    for s, hs in tracker.memory.hypotheses.items()
                }
                tracker = Tracker.restore(
                    parser, lock, json.loads(json.dumps(tracker.snapshot()))
                )
                memory, ledger = tracker.memory, tracker.ledger
                for span, values in before.items():
                    max_drift = max(
                        max_drift,
                        max(
                            abs(a - h.probability)
                            for a, h in zip(values, memory.hypotheses[span])
                        ),
                    )
                mid_dialogue_restarts += 1
        restored = WorkingMemory.restore(json.loads(json.dumps(memory.snapshot())))
        IndexedEvidenceLedger.restore(
            restored, json.loads(json.dumps(ledger.snapshot()))
        )
        for span, hs in memory.hypotheses.items():
            max_drift = max(
                max_drift,
                max(
                    abs(a.probability - b.probability)
                    for a, b in zip(hs, restored.hypotheses[span])
                ),
            )
        reports.append(
            dict(
                id=dialogue["id"],
                turns=turn_reports,
                packets=len(ledger.packets),
                retired=len(ledger.retired),
            )
        )
        censored_corrections += len(pending)
    total = Counter()
    for d in reports:
        for t in d["turns"]:
            for key, value in t.items():
                if isinstance(value, int):
                    total[key] += value
    denominator = max(total["correction_events"], 1)
    report = dict(
        dialogues=len(reports),
        totals=dict(total),
        automatic_correction_accuracy=total["incremental_corrections"] / denominator,
        snapshot_correction_accuracy=total["snapshot_corrections"] / denominator,
        gold_oracle_correction_accuracy=total["gold_oracle_corrections"] / denominator,
        paired_improvement=0.0 if state_divergence == 0 else None,
        paired_interval=[0.0, 0.0] if state_divergence == 0 else None,
        multiplicity_adjusted_interval=[0.0, 0.0] if state_divergence == 0 else None,
        gate="FAIL" if state_divergence == 0 else "INCONCLUSIVE",
        max_replay_restart_drift=max_drift,
        snapshot_incremental_state_divergence=state_divergence,
        mid_dialogue_restarts=mid_dialogue_restarts,
        time_to_correct=dict(
            resolved=len(correction_delays),
            censored=censored_corrections,
            user_turn_delays=dict(Counter(correction_delays)),
            median_resolved=float(np.median(correction_delays))
            if correction_delays
            else None,
        ),
        post_lock_reporting_extension="Time-to-correct and exact correction-link metrics added after initial final run; locked parser, calibration and primary comparisons unchanged. Explicit input ordering and full tracker checkpoints verified.",
        extraction=dict(extraction),
        timings={
            k: dict(
                p50=float(np.quantile(v, 0.5)),
                p95=float(np.quantile(v, 0.95)),
                total=sum(v),
            )
            for k, v in times.items()
        },
        annotations="Source gold spans/copy-from; correction and retraction labels derived from state changes",
        agreement="NOT AVAILABLE: no independent second human annotation",
        limitations=[
            "Task slot/value states, not general WordNet sense disambiguation",
            "Automatic literal/domain parser trained on 600 dialogues; no neural inference",
            "Exact source spans under-cover categorical mentions; metrics are against supplied spans",
            "No supervised negation/modality/scope gold; these quality subgroups remain unmeasured",
            "Gold state replay uses gold candidate proposals as an oracle; automatic decisions use packet posterior argmax, including unknown",
            "System claims retained as source context but not asserted as user preferences",
            "Hybrid full-prefix fallback has identical predictions to the matched full-prefix baseline",
            "Explicit deletions unsupported by automatic parser; counted, not silently dropped",
        ],
        rows=reports,
    )
    for prefix in ("spans", "coreferences", "corrections"):
        report["extraction"][prefix + "_precision"] = extraction[
            "true_positive_" + prefix
        ] / max(extraction["predicted_" + prefix], 1)
        report["extraction"][prefix + "_recall"] = extraction[
            "true_positive_" + prefix
        ] / max(extraction["gold_" + prefix], 1)
    save(root / "natural-dialogue-results.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-5")
    p.add_argument("--phase", choices=["prepare", "lock", "evaluate"], required=True)
    a = p.parse_args()
    globals()[a.phase](a.root)
