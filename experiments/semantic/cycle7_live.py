"""Bounded local action dispatch, separate from cached outcome replay."""

import json
import time
from pathlib import Path

from perception.contracts import digest

from .cycle4_corpus import save
from .cycle7_active import assign, cohort
from .cycle7_dialogue import Linker, load, observations
from .cycle7_observations import inputs
from .cycle7_observations import run as extract
from .cycle7_resources import check_lease


def run(root=".semantic/cycle-7"):
    root = Path(root)
    check_lease(root)
    lock = json.loads((root / "active-selection.json").read_text())
    start = time.monotonic()
    rows = cohort(root, "development")
    rows = sorted(rows, key=lambda r: digest(["live-action", r["id"]]))[:8]
    chosen = assign(rows, lock, lock["cost_weight"])
    selected = lock["selected_observer"]
    fresh = {}
    for kind in ("coref", "generative"):
        ids = {r["id"] for r, a in zip(rows, chosen) if a == kind}
        if selected == kind:
            ids.update(r["id"] for r in rows)
        if not ids:
            continue
        if any(
            (root / ("learned-" + kind + "-live") / (digest(i) + ".json")).exists()
            for i in ids
        ):
            raise ValueError(
                "Fresh live invocation already exists; preserve attempt and choose a new explicit run identity"
            )
        extract(root, kind, "pilot", ids, True)
        for identifier in ids:
            value = json.loads(
                (
                    root
                    / ("learned-" + kind + "-live")
                    / (digest(identifier) + ".json")
                ).read_text()
            )
            cached = json.loads(
                (
                    root / ("learned-" + kind) / (digest(identifier) + ".json")
                ).read_text()
            )
            fresh[kind, identifier] = dict(
                id=identifier,
                action=kind,
                status=value["status"],
                seconds=value["seconds"],
                observation_parity=value["observations"] == cached["observations"],
            )
    source = {r["id"]: r for r in inputs(root)}
    corpus, schemas = load(root)
    dialogues = {d["id"]: d for d in corpus["development"]}
    linker = Linker(corpus, schemas)
    nlp = None
    if "parser" in chosen or selected == "parser":
        import spacy

        nlp = spacy.load("en_core_web_sm")
    if nlp is not None:
        for r, a in zip(rows, chosen):
            if a != "parser" and selected != "parser":
                continue
            row = source[r["id"]]
            text = row["text"][row["current_start"] :]
            t = time.monotonic()
            doc = nlp(text)
            spans = {(e.start_char, e.end_char, "entity") for e in doc.ents}
            spans |= {
                (c.start_char, c.end_char, "noun-chunk")
                for c in doc.noun_chunks
                if c.root.pos_ in {"PROPN", "NOUN", "NUM"}
            }
            linked = linker.link(
                text,
                row["text"][: row["current_start"]],
                linker.spans(text),
                sorted(spans),
            )
            fresh["parser", r["id"]] = dict(
                id=r["id"],
                action="parser",
                seconds=time.monotonic() - t,
                status="EXECUTED",
                source_valid_spans=len(linked),
                observation_parity=None,
            )
    dispatch = []
    for r, a in zip(rows, chosen):
        check_lease(root)
        t = time.monotonic()
        details = {}
        if a == "episodic":
            d = dialogues[r["dialogue"]]
            packets = observations(root, d, "conservative")
            state = {}
            seen = set()
            duplicates = 0
            for turn in d["turns"]:
                for o in packets.get(turn["id"], []):
                    identity = (
                        o["observation_id"],
                        o["start"],
                        o["end"],
                        o["slot"],
                        o["value"],
                    )
                    if identity in seen:
                        duplicates += 1
                        continue
                    seen.add(identity)
                    if not o.get("negated") and not o.get("modality"):
                        state[o["slot"]] = o["value"]
                if turn["id"] == r["id"]:
                    break
            details = dict(
                evidence_packets=len(seen),
                duplicates_rejected=duplicates,
                binding_count=len(state),
                state_hash=digest(state),
            )
            seconds = time.monotonic() - t
        elif a in ("coref", "generative", "parser"):
            details = fresh[a, r["id"]]
            seconds = details["seconds"]
        else:
            seconds = time.monotonic() - t
        dispatch.append(
            dict(
                id=r["id"],
                action=a,
                source="Pinned local packet store or extractor",
                permission="local",
                declared_cost=lock["costs"][a],
                measured_execution_seconds=seconds,
                details=details,
            )
        )
    report = dict(
        actions=dispatch,
        selected_observer=selected,
        fresh_extractor=list(fresh.values()),
        seconds=time.monotonic() - start,
        scope="Eight development rows; actual chosen local action dispatch plus forced selected-extractor diagnostic on the same rows. No external actions, no human answers, no final labels; final policy outcome comparisons remain held-out replay.",
        all_outputs_remain_untrusted=True,
    )
    save(root / "live-action-results.json", report)
    save("docs/semantic-perception/cycle-7-live-action-results.json", report)


if __name__ == "__main__":
    run()
