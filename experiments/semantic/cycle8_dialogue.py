"""Text-only MultiWOZ 2.2 observations and matched state-revision experiments."""

import argparse
import gzip
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from perception.contracts import UNKNOWN, Message, digest, record
from perception.evidence import EvidencePacket
from perception.indexed_ledger import IndexedEvidenceLedger
from perception.memory import WorkingMemory

from .cycle4_corpus import save
from .cycle5_calibrate import predict
from .cycle6_corpus import sha
from .cycle6_primary import fit_logistic
from .cycle8_resources import check_lease

STOP = set(
    "a an the to of in on for and or with is are was were be i you it this that me my your please want would like need can could have has do does some any at as from by about".split()
)
WORD = re.compile(r"\w+", re.UNICODE)


def words(text):
    return set(WORD.findall(text.casefold())) - STOP


def load(root, final=False):
    root = Path(root)
    summary = json.loads((root / "multiwoz-summary.json").read_text())
    if (
        sha(root / "multiwoz-corpus.json") != summary["corpus_sha256"]
        or sha(root / "multiwoz-schemas.json") != summary["schemas_sha256"]
    ):
        raise ValueError("MultiWOZ 2.2 corpus or schemas changed")
    corpus = json.loads((root / "multiwoz-corpus.json").read_text())
    if any("labels" in d for d in corpus["final"]):
        raise ValueError("Final annotations leaked into observation inputs")
    if final:
        from .cycle8_lock import verify_final_locks

        verify_final_locks(root)
        if sha(root / "multiwoz-sealed-labels.json") != summary["labels_sha256"]:
            raise ValueError("MultiWOZ 2.2 final annotation checksum mismatch")
        labels = json.loads((root / "multiwoz-sealed-labels.json").read_text())
        expected = {
            t["id"]
            for d in corpus["final"]
            for t in d["turns"]
            if t["speaker"] == "USER"
        }
        if set(labels) != expected:
            raise ValueError("MultiWOZ 2.2 final annotation coverage mismatch")
        for dialogue in corpus["final"]:
            dialogue["labels"] = {
                t["id"]: labels[t["id"]]
                for t in dialogue["turns"]
                if t["speaker"] == "USER"
            }
    return corpus, json.loads((root / "multiwoz-schemas.json").read_text())


class Linker:
    def __init__(self, corpus, schemas):
        self.slots, self.vocabulary, self.frequency = {}, defaultdict(set), Counter()
        for service, schema in schemas.items():
            for slot in schema["slots"]:
                key = service + "." + slot["name"]
                self.slots[key] = dict(
                    categorical=slot["is_categorical"],
                    terms=words(
                        slot["description"] + " " + slot["name"].replace("_", " ")
                    ),
                    service_terms=words(
                        schema["description"] + " " + re.sub(r"[_\d]+", " ", service)
                    ),
                )
                for value in slot.get("possible_values", []):
                    self.vocabulary[key].add(value.casefold())
        for dialogue in corpus["train"]:
            for label in dialogue["labels"].values():
                for slot, values in label["state"].items():
                    self.vocabulary[slot].update(v.casefold() for v in values)
                    self.frequency[slot] += 1
        self.lookup = defaultdict(set)
        self.first = defaultdict(set)
        for slot, values in self.vocabulary.items():
            for value in values:
                terms = tuple(m.group().casefold() for m in WORD.finditer(value))
                if terms:
                    self.lookup[terms].add((slot, value))
                    self.first[terms[0]].add(terms)
        self.identity = digest({k: sorted(v) for k, v in self.vocabulary.items()})

    def spans(self, text):
        matches = list(WORD.finditer(text))
        terms = [m.group().casefold() for m in matches]
        result = []
        for i, word in enumerate(terms):
            for phrase in sorted(self.first.get(word, ()), key=lambda t: (-len(t), t)):
                if tuple(terms[i : i + len(phrase)]) == phrase:
                    result.append(
                        (
                            matches[i].start(),
                            matches[i + len(phrase) - 1].end(),
                            self.lookup[phrase],
                        )
                    )
        # Prefer whole phrases; overlapping shorter aliases are not independent observations.
        selected = []
        for start, end, links in sorted(result, key=lambda x: (-(x[1] - x[0]), x[0])):
            if not any(start < b and end > a for a, b, _ in selected):
                selected.append((start, end, links))
        return sorted(selected)

    def link(self, text, prefix, spans, parsed=None):
        local = words(text)
        context = words(prefix[-800:] + " " + text)
        candidates = list(spans)
        if parsed:
            for start, end, kind in parsed:
                if any(start < b and end > a for a, b, _ in candidates):
                    continue
                terms = tuple(
                    m.group().casefold() for m in WORD.finditer(text[start:end])
                )
                links = self.lookup.get(terms)
                if not links:
                    value = text[start:end].casefold()
                    links = {
                        (slot, value)
                        for slot, meta in self.slots.items()
                        if not meta["categorical"]
                    }
                candidates.append((start, end, links))
        observations = []
        for start, end, links in candidates:
            choices = []
            for slot, value in links:
                meta = self.slots[slot]
                lexical = len(local & meta["terms"]) / math.sqrt(
                    max(1, len(meta["terms"]))
                )
                service = len(context & meta["service_terms"]) / math.sqrt(
                    max(1, len(meta["service_terms"]))
                )
                score = 2 * lexical + service + 0.01 * math.log1p(self.frequency[slot])
                choices.append((score, slot, value))
            choices.sort(key=lambda c: (-c[0], c[1], c[2]))
            if not choices:
                continue
            score, slot, value = choices[0]
            before = text[max(0, start - 24) : start]
            observations.append(
                dict(
                    start=start,
                    end=end,
                    slot=slot,
                    value=value,
                    score=score,
                    margin=score - choices[1][0] if len(choices) > 1 else score,
                    alternatives=[
                        dict(slot=k, value=v, score=s) for s, k, v in choices[:3]
                    ],
                    known=value in self.vocabulary.get(slot, ()),
                    negated=bool(
                        re.search(
                            r"\b(?:not|no|never|without)\s+(?:a |an |the )?$",
                            before,
                            re.I,
                        )
                    ),
                    modality=bool(
                        re.search(r"\b(?:might|maybe|perhaps|could)\b", before, re.I)
                    ),
                    correction_cue=bool(
                        re.search(
                            r"\b(?:actually|instead|rather|sorry|change|correction)\b",
                            text,
                            re.I,
                        )
                    ),
                    scope="local lexical cue; dependency/coreference validation unavailable",
                )
            )
        return sorted(observations, key=lambda o: (o["start"], o["end"], o["slot"]))


def extract(root, parser=False, pilot=False):
    root = Path(root)
    corpus, schemas = load(root)
    linker = Linker(corpus, schemas)
    output = root / ("multiwoz-parser" if parser else "multiwoz-conservative")
    output.mkdir(exist_ok=True)
    nlp = None
    if parser:
        deadline, _ = check_lease(root)
        if not pilot:
            previous = json.loads((root / "multiwoz-parser-pilot.json").read_text())
            count = sum(
                t["speaker"] == "USER"
                for split in ("calibration", "development", "final")
                for d in corpus[split]
                for t in d["turns"]
            )
            forecast = (
                previous["seconds"] / max(1, previous["new_user_turns"]) * count * 1.5
                + 120
            )
            admission = dict(
                status=(
                    "ADMITTED"
                    if forecast < deadline - time.time()
                    else "RESOURCE_BLOCKED"
                ),
                forecast_seconds=forecast,
                available_seconds=deadline - time.time(),
                user_turns=count,
            )
            save(root / "multiwoz-parser-admission.json", admission)
            if admission["status"] != "ADMITTED":
                return
        lock = json.loads((root / "parser-lock.json").read_text())
        for entry in lock["files"]:
            if sha(Path(lock["path"]) / entry["path"]) != entry["sha256"]:
                raise ValueError("Parser checkpoint changed")
        import spacy

        nlp = spacy.load("en_core_web_sm")
    identity = dict(
        vocabulary_hash=linker.identity,
        corpus_hash=sha(root / "multiwoz-corpus.json"),
        parser_assets_hash=sha(root / "parser-lock.json") if parser else None,
        schema=(
            "multiwoz-text-only-production-structure-v2"
            if parser
            else "multiwoz-text-only-v1"
        ),
        no_gold_service_input=True,
    )
    if (output / "identity.json").exists() and json.loads(
        (output / "identity.json").read_text()
    ) != identity:
        raise ValueError("Observation cache identity changed")
    save(output / "identity.json", identity)
    completed, turns, seconds = 0, 0, 0.0
    # Training labels build the vocabulary; parsing training text is unnecessary.
    for split in ("calibration", "development", "final"):
        if pilot and split != "development":
            continue
        for dialogue in corpus[split][:8] if pilot else corpus[split]:
            path = output / (digest(dialogue["id"]) + ".json.gz")
            if path.exists():
                continue
            start = time.perf_counter()
            users = [t for t in dialogue["turns"] if t["speaker"] == "USER"]
            parsed, structured = {}, {}
            if parser:
                check_lease(root)
                for turn, doc in zip(
                    users, nlp.pipe([t["text"] for t in users], batch_size=32)
                ):
                    check_lease(root)
                    proposed = {(e.start_char, e.end_char, "entity") for e in doc.ents}
                    proposed |= {
                        (c.start_char, c.end_char, "noun-chunk")
                        for c in doc.noun_chunks
                        if c.root.pos_ in {"PROPN", "NOUN", "NUM"}
                    }
                    parsed[turn["id"]] = sorted(proposed)
                    from perception.context import SpacyExtractor
                    from perception.observations import ObservationExtractor

                    # Reuse the actual parsed Doc, so the production adapter adds no second neural forward.
                    adapter = ObservationExtractor(SpacyExtractor(nlp=lambda text: doc))
                    message = Message(
                        turn["id"],
                        "multiwoz",
                        dialogue["id"],
                        str(turn["turn"]),
                        turn["text"],
                        dialogue["id"],
                    )
                    spans, relations = adapter.extract(message)
                    structured[turn["id"]] = dict(
                        spans=[record(s) for s in spans],
                        relations=[record(r) for r in relations],
                    )
            context, records = "", {}
            for turn in dialogue["turns"]:
                if turn["speaker"] == "USER":
                    observations = linker.link(
                        turn["text"],
                        context,
                        linker.spans(turn["text"]),
                        parsed.get(turn["id"]),
                    )
                    for observation in observations:
                        observation.update(
                            observation_id=turn["id"],
                            source_id=dialogue["id"],
                            original_text_hash=digest(turn["text"]),
                        )
                    records[turn["id"]] = observations
                context += "\n" + turn["text"]
            elapsed = time.perf_counter() - start
            payload = dict(
                dialogue_id=dialogue["id"],
                split=split,
                observations=records,
                structured=structured,
                seconds=elapsed,
                user_turns=len(users),
                identity_hash=digest(identity),
            )
            temporary = path.with_suffix(".tmp")
            temporary.write_bytes(gzip.compress(json.dumps(payload).encode(), mtime=0))
            temporary.replace(path)
            completed += 1
            turns += len(users)
            seconds += elapsed
            if completed % 100 == 0:
                print(
                    json.dumps(
                        dict(
                            parser=parser,
                            completed=completed,
                            turns=turns,
                            seconds=seconds,
                        )
                    ),
                    flush=True,
                )
    save(
        root
        / (
            "multiwoz-parser-pilot.json"
            if pilot
            else (
                "multiwoz-parser-receipt.json"
                if parser
                else "multiwoz-conservative-receipt.json"
            )
        ),
        dict(
            identity=identity,
            new_dialogues=completed,
            new_user_turns=turns,
            seconds=seconds,
            cached_dialogues=len(list(output.glob("*.json.gz"))),
            input_scope="No final annotations loaded",
        ),
    )


def observations(root, dialogue, arm):
    if arm == "gold":
        return {
            tid: [
                dict(
                    slot=k,
                    value=v.casefold(),
                    start=s["start"],
                    end=s["end"],
                    score=1.0,
                    margin=1.0,
                    known=True,
                    negated=False,
                    modality=False,
                    correction_cue=label["explicit_correction_cue"],
                    source_id=dialogue["id"],
                    observation_id=tid,
                )
                for s in label["slots"]
                for k in [s["slot"]]
                for v in (s["values"] or [s["surface"]])
            ]
            for tid, label in dialogue["labels"].items()
        }
    directory = Path(root) / (
        "multiwoz-parser" if arm == "parser" else "multiwoz-conservative"
    )
    record = json.loads(
        gzip.decompress(
            (directory / (digest(dialogue["id"]) + ".json.gz")).read_bytes()
        )
    )
    identity = json.loads((directory / "identity.json").read_text())
    if (
        record["identity_hash"] != digest(identity)
        or record["dialogue_id"] != dialogue["id"]
    ):
        raise ValueError("Observation cache identity mismatch")
    expected = {t["id"] for t in dialogue["turns"] if t["speaker"] == "USER"}
    if set(record["observations"]) != expected:
        raise ValueError("Observation cache turn coverage mismatch")
    return record["observations"]


def observation_features(observation):
    return [
        observation["score"],
        observation["margin"],
        float(observation["known"]),
        float(observation["negated"]),
        float(observation["modality"]),
    ]


def select(root):
    root = Path(root)
    corpus, schemas = load(root)
    linker = Linker(corpus, schemas)
    result = dict(
        corpus_hash=sha(root / "multiwoz-corpus.json"),
        vocabulary_hash=linker.identity,
        methods={},
        pln_subset_dialogues=64,
        pln_subset_order="sha256 source-prefixed dialogue ID",
        independent_annotation_validation=False,
    )
    for arm in ("conservative", "parser", "gold"):
        x, y = [], []
        for dialogue in corpus["calibration"]:
            for tid, values in observations(root, dialogue, arm).items():
                label = dialogue["labels"][tid]
                for value in values:
                    x.append(observation_features(value))
                    y.append(
                        value["value"]
                        in [v.casefold() for v in label["state"].get(value["slot"], [])]
                    )
        fit = fit_logistic(x, y, 1.0)
        result["methods"][arm] = dict(
            calibration_fit=fit,
            calibration_observations=len(y),
            calibration_correct_prevalence=float(np.mean(y)),
            truth_conversion="Calibrate observed support against current slot state; PLN strength conversion separately fit in natural quality experiment",
        )
    # No final-label driven choice: all three trackers and both automatic parsers remain reported.
    save(root / "dialogue-selection.json", result)
    save("docs/semantic-perception/cycle-8-dialogue-selection.json", result)
    print(json.dumps(result), flush=True)


def state_tracker(dialogue, observed, method, fit, vocabulary, use_ledger=True):
    counts, state, histories = defaultdict(Counter), {}, {}
    memory = WorkingMemory()
    ledger = (
        IndexedEvidenceLedger(memory, ["cycle6-dialogue:" + digest(fit)])
        if use_ledger
        else None
    )
    packet_count, replay_drift = 0, 0.0
    for turn in dialogue["turns"]:
        if turn["speaker"] != "USER":
            continue
        tid = turn["id"]
        values = observed[tid]
        grouped = defaultdict(list)
        for value in values:
            grouped[value["slot"]].append(value)
        for slot, proposals in grouped.items():
            for value in proposals:
                if value["negated"]:
                    counts[slot].pop(value["value"], None)
                    if state.get(slot) == value["value"]:
                        state.pop(slot, None)
                    continue
                confidence = float(
                    predict(fit, np.array([observation_features(value)]))[0]
                )
                counts[slot][value["value"]] += confidence
                replacement = method == "snapshot" or (
                    method == "hybrid" and value["correction_cue"]
                )
                if replacement:
                    state[slot] = value["value"]
                elif counts[slot]:
                    state[slot] = max(
                        counts[slot],
                        key=lambda v: (counts[slot][v], v == value["value"], v),
                    )
            if slot not in state:
                continue
            if ledger:
                candidates = sorted(counts[slot])
                if state[slot] not in candidates:
                    candidates.append(state[slot])
                # The snapshot is a sufficient summary of this entire prefix;
                # it replaces, rather than multiplies, earlier overlapping prefixes.
                raw = {v: (4.0 if v == state[slot] else 1.0) for v in candidates}
                raw[UNKNOWN] = 1.0
                packet = EvidencePacket(
                    slot,
                    [t["id"] for t in dialogue["turns"] if t["turn"] <= turn["turn"]],
                    dialogue["id"],
                    str(turn["turn"]),
                    raw,
                    "cycle6-dialogue:" + digest(fit),
                    "prefix:" + slot,
                    kind="snapshot",
                    scope={
                        "probability_claim": False,
                        "method": method,
                        "calibration_fit": digest(fit),
                    },
                )
                ledger.apply(packet, candidates)
                before = [h.probability for h in memory.hypotheses[slot]]
                assert ledger.apply(packet, candidates)["replay"]
                after = [h.probability for h in memory.hypotheses[slot]]
                replay_drift = max(
                    replay_drift, max(abs(a - b) for a, b in zip(before, after))
                )
                packet_count += 1
        histories[tid] = dict(state)
    return histories, dict(
        packets=packet_count,
        replay_drift=replay_drift,
        scope="State decisions use calibrated observation weights; ledger replay is structural, not a posterior-quality claim",
    )


def grouped_interval(a, b, groups, family=3):
    names = sorted(set(groups))
    lookup = {name: i for i, name in enumerate(names)}
    g = np.array([lookup[x] for x in groups])
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(7)
    draws = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=2000)
    sums = np.bincount(g, weights=a - b, minlength=len(names))
    counts = np.bincount(g, minlength=len(names))
    samples = (draws @ sums) / (draws @ counts)
    return dict(
        estimate=float((a - b).mean()),
        nominal=np.quantile(samples, [0.025, 0.975]).tolist(),
        adjusted=np.quantile(samples, [0.025 / family, 1 - 0.025 / family]).tolist(),
        repetitions=2000,
        seed=7,
        family=family,
        dialogues=len(names),
        events=len(a),
        adequate=len(names) >= 5 and len(a) >= 20,
    )


def evaluate(root):
    root = Path(root)
    corpus, schemas = load(root, True)
    linker = Linker(corpus, schemas)
    lock = json.loads((root / "dialogue-selection.json").read_text())
    result = dict(
        corpus_hash=sha(root / "multiwoz-corpus.json"),
        methods={},
        comparisons={},
        gold_scope="Oracle noncategorical spans and slot links only; not full gold slot-state delivery",
        coreference_scope="No gold coreference or scope annotations; component gates inconclusive",
    )
    event_scores, groups = {}, None
    for arm in ("conservative", "parser", "gold"):
        fit = lock["methods"][arm]["calibration_fit"]
        for method in ("snapshot", "incremental", "hybrid"):
            name = arm + "/" + method
            outcomes, identifiers, turns_correct, slot_correct, total_slots = (
                [],
                [],
                [],
                0,
                0,
            )
            tp, predicted, actual, packets, max_drift = 0, 0, 0, 0, 0.0
            latency, censored = [], 0
            disjoint_replacements, overlap_changes = [], []
            deletion_events = deletion_resolved = 0
            trajectories = []
            started = time.perf_counter()
            for di, dialogue in enumerate(corpus["final"]):
                observed = observations(root, dialogue, arm)
                # All events are evaluated; actual ledger mechanics run on a fixed first-64 hash subset.
                history, receipt = state_tracker(
                    dialogue,
                    observed,
                    method,
                    fit,
                    linker.vocabulary,
                    use_ledger=di < 64,
                )
                packets += receipt["packets"]
                max_drift = max(max_drift, receipt["replay_drift"])
                tids = list(history)
                for pos, tid in enumerate(tids):
                    gold = dialogue["labels"][tid]
                    state = history[tid]
                    deletion_events += len(gold["deleted"])
                    deletion_resolved += sum(
                        slot not in state for slot in gold["deleted"]
                    )
                    correct = {
                        k: state.get(k) in [v.casefold() for v in values]
                        for k, values in gold["state"].items()
                    }
                    slot_correct += sum(correct.values())
                    total_slots += len(correct)
                    turns_correct.append(
                        bool(set(state) == set(gold["state"]) and all(correct.values()))
                    )
                    expected = {
                        (s["slot"], s["start"], s["end"]) for s in gold["slots"]
                    }
                    got = {
                        (o["slot"], o["start"], o["end"])
                        for o in observed[tid]
                        if not linker.slots[o["slot"]]["categorical"]
                    }
                    tp += len(expected & got)
                    predicted += len(got)
                    actual += len(expected)
                    for slot, correction in gold["corrections"].items():
                        acceptable = {v.casefold() for v in correction["after"]}
                        outcomes.append(state.get(slot) in acceptable)
                        before = {v.casefold() for v in correction["before"]}
                        (
                            overlap_changes
                            if before & acceptable
                            else disjoint_replacements
                        ).append(state.get(slot) in acceptable)
                        identifiers.append(dialogue["id"])
                        stop = next(
                            (
                                j
                                for j in range(pos + 1, len(tids))
                                if not acceptable.intersection(
                                    v.casefold()
                                    for v in dialogue["labels"][tids[j]]["state"].get(
                                        slot, []
                                    )
                                )
                            ),
                            len(tids),
                        )
                        trajectory = [
                            history[tids[j]].get(slot) in acceptable
                            for j in range(pos, stop)
                        ]
                        recovered = next(
                            (j for j, correct in enumerate(trajectory) if correct),
                            None,
                        )
                        if recovered is None:
                            censored += 1
                        else:
                            latency.append(recovered)
                        trajectories.append(
                            dict(
                                dialogue=dialogue["id"],
                                observation=tid,
                                slot_hash=digest(slot),
                                correct_by_user_turn=trajectory,
                                recovered_user_turns=recovered,
                                right_censored=recovered is None,
                                horizon_user_turns=stop - pos,
                            )
                        )
            event_scores[name] = np.array(outcomes, float)
            if groups is None:
                groups = identifiers
            assert groups == identifiers
            result["methods"][name] = dict(
                correction_events=len(outcomes),
                corrected=int(sum(outcomes)),
                correction_accuracy=float(np.mean(outcomes)),
                correction_subgroups=dict(
                    disjoint_replacement_events=len(disjoint_replacements),
                    disjoint_replacement_accuracy=(
                        float(np.mean(disjoint_replacements))
                        if disjoint_replacements
                        else None
                    ),
                    overlapping_acceptable_set_changes=len(overlap_changes),
                    overlapping_set_change_accuracy=(
                        float(np.mean(overlap_changes)) if overlap_changes else None
                    ),
                    primary_population="All preregistered nonempty state changes, unchanged; subgroups are descriptive",
                ),
                deletion_events=deletion_events,
                resolved_deletions=deletion_resolved,
                deletion_scope="Descriptive same-turn removal; not included in the nonempty-change primary gate",
                user_turns=len(turns_correct),
                joint_state_accuracy=float(np.mean(turns_correct)),
                gold_slot_accuracy=slot_correct / max(1, total_slots),
                gold_slot_denominator=total_slots,
                component_exact_span_link=dict(
                    true_positive=tp,
                    predicted=predicted,
                    gold=actual,
                    precision=tp / max(1, predicted),
                    recall=tp / max(1, actual),
                    f1=2 * tp / max(1, predicted + actual),
                ),
                recovered_correction_latency=dict(
                    observed=len(latency),
                    right_censored=censored,
                    median_user_turns=float(np.median(latency)) if latency else None,
                    scope="Right-censor at the next incompatible gold slot change/deletion or dialogue end",
                ),
                ledger_packets_on_fixed64=packets,
                maximum_replay_drift=max_drift,
                seconds=time.perf_counter() - started,
            )
            trajectory_path = root / (
                "correction-trajectories-" + name.replace("/", "-") + ".json.gz"
            )
            trajectory_path.write_bytes(
                gzip.compress(json.dumps(trajectories).encode(), mtime=0)
            )
            result["methods"][name]["trajectory_sha256"] = sha(trajectory_path)
            save(root / "dialogue-results.json", result)
            print(json.dumps(dict(method=name, **result["methods"][name])), flush=True)
    for name in ("conservative/incremental", "parser/incremental", "parser/hybrid"):
        baseline = name.split("/")[0] + "/snapshot"
        comparison = grouped_interval(
            event_scores[name], event_scores[baseline], groups
        )
        comparison["gate"] = (
            "PASS"
            if comparison["adequate"]
            and comparison["estimate"] >= 0.1
            and comparison["adjusted"][0] > 0
            else "FAIL"
        )
        result["comparisons"][name] = dict(baseline=baseline, **comparison)
    save(root / "dialogue-results.json", result)
    save("docs/semantic-perception/cycle-8-dialogue-metrics.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["conservative", "parser", "selection", "final"])
    p.add_argument("--root", default=".semantic/cycle-8")
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    if a.stage in {"conservative", "parser"}:
        extract(a.root, a.stage == "parser", a.pilot)
    elif a.stage == "selection":
        select(a.root)
    else:
        evaluate(a.root)
