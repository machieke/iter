"""Cycle 15 configured worker fixtures and exact structured answer expectations."""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from perception.atomspace import AtomSpace, identity, canonical
from perception.atom_service import AtomServer
from perception.contracts import Message
from perception.integrated_profile import read_profile
from perception.integrated_runtime import enqueue, tool
from perception.storage import SQLiteStore
from .cycle14_runtime import configuration as old_configuration, RUNTIME, REPO, TEXT
from .cycle15_common import ROOT
from .cycle4_corpus import save


def configuration(root, profile=None):
    config = old_configuration(root, profile)
    config.update(
        resource_root=str(ROOT.resolve()),
        encoder_output=str((ROOT / "runtime-views").resolve()),
    )
    return config


def expected(
    mid,
    text,
    trigger,
    kind,
    bindings,
    context,
    polarity="POSITIVE",
    modality="ASSERTED",
    attribution="DIRECT",
    quotation="UNQUOTED",
    temporal="UNKNOWN",
    resolution="SOURCE_QUALIFIED_INTERPRETATION",
):
    start = text.index(trigger)
    trigger_span = [start, start + len(trigger)]
    roles = []
    for role, word, last in bindings:
        at = text.rfind(word) if last else text.index(word)
        roles.append(dict(role=role, head=[at, at + len(word)], message=mid))
    return dict(
        message=mid,
        event=identity(
            "event-v1", mid, identity("occurrence", mid, [trigger_span]), kind
        ),
        predicate="predicate:" + kind,
        bindings=roles,
        polarity=polarity,
        modality=modality,
        attribution=attribution,
        quotation=quotation,
        time=temporal,
        resolution=resolution,
        context=context,
        trigger=trigger_span,
    )


def check(response, specs):
    value = response.get("result", response)
    actual = value.get("answers", []) if isinstance(value, dict) else []
    records = []
    # Frame-specific aliases here are authored expectations for repair/inspect/
    # overheat only, never a universal ARG0/Agent conversion in native state.
    aliases = {
        "agent": {"agent", "external:ARG0"},
        "patient": {"patient", "external:ARG1"},
        "participant": {"participant", "external:ARG1"},
    }
    for spec in specs:
        found = [a for a in actual if a.get("event") == spec["event"]]
        failures = []
        if not found:
            failures.append("event")
        for answer in found:
            bad = [
                k
                for k in [
                    "message",
                    "predicate",
                    "polarity",
                    "modality",
                    "attribution",
                    "quotation",
                    "time",
                    "resolution",
                ]
                if answer.get(k) != spec[k]
            ]
            if value.get("context") != spec["context"]:
                bad.append("context")
            if answer.get("contract") != "native-answers-v15":
                bad.append("contract")
            if not answer.get("active_evidence"):
                bad.append("active_evidence")
            own = answer.get("evidence_occurrence")
            if not own or own[2] != spec["message"] or own[3] != [spec["trigger"]]:
                bad.append("evidence_trigger")
            for binding in spec["bindings"]:
                possible = [
                    b
                    for b in answer.get("bindings", [])
                    if b["role"] in aliases.get(binding["role"], {binding["role"]})
                ]
                if not any(
                    o["message"] == binding["message"]
                    and o["components"] == [binding["head"]]
                    for b in possible
                    for o in b["occurrences"]
                ):
                    bad.append(
                        "binding:" + binding["role"] + ":" + str(binding["head"])
                    )
            for role in {b["role"] for b in spec["bindings"]}:
                required = Counter(
                    (b["message"], tuple(b["head"]))
                    for b in spec["bindings"]
                    if b["role"] == role
                )
                observed = Counter()
                for binding in answer.get("bindings", []):
                    if binding["role"] not in aliases.get(role, {role}):
                        continue
                    occurrences = binding["occurrences"]
                    heads = [
                        o
                        for o in occurrences
                        if o.get("binding") in {"ROLE_HEAD_ONLY", "ORACLE_HEAD"}
                    ]
                    participant_heads = set()
                    for occurrence in heads or occurrences:
                        if len(occurrence["components"]) == 1:
                            participant_heads.add(
                                (
                                    occurrence["message"],
                                    tuple(occurrence["components"][0]),
                                )
                            )
                        else:
                            bad.append("unrepresented_required_head:" + role)
                    if not occurrences:
                        bad.append("unresolved_required_participant:" + role)
                    observed.update(participant_heads)
                if observed != required:
                    bad.append("participant_collection:" + role)
            if not bad:
                failures = []
                break
            failures = bad
        records.append(
            dict(
                event=spec["event"],
                correct=bool(found) and not failures,
                missing=failures,
            )
        )
    return dict(
        correct=bool(specs) and all(r["correct"] for r in records), records=records
    )


def main_expectations(scenario):
    if scenario == "correction":
        text = "Alice inspected the engine. She repaired the pump."
        return [
            expected(
                "main-2",
                text,
                "inspected",
                "inspect",
                [("agent", "Alice", False), ("patient", "engine", False)],
                "main-loop",
            ),
            expected(
                "main-2",
                text,
                "repaired",
                "repair",
                [("agent", "Alice", False), ("patient", "pump", False)],
                "main-loop",
            ),
        ]
    return [
        expected(
            "main-1",
            TEXT,
            "repaired",
            "repair",
            [("agent", "mechanic", False), ("patient", "engine", False)],
            "main-loop",
        ),
        expected(
            "main-1",
            TEXT,
            "overheated",
            "overheat",
            [("participant", "engine", True)],
            "main-loop",
        ),
    ]


def derivation_withdrawn(before, after, source_groups):
    """PLN stamps native Support source groups, not per-assertion Evidence IDs."""
    return (
        before.get("premises", 0) > 0
        and bool(set(source_groups).intersection(before.get("stamps", [])))
        and after.get("premises") == 0
        and after.get("answer") == "()"
        and not after.get("stamps")
    )


def fixtures(output, profile=None):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = configuration(output, profile)
    save(
        output / "config.json",
        {k: v for k, v in config.items() if not k.startswith("_")},
    )
    cases = [
        (
            "direction",
            "Mira repaired the pump.",
            "repaired",
            "repair",
            [("agent", "Mira", False), ("patient", "pump", False)],
            {},
        ),
        (
            "reverse",
            "The pump repaired Mira.",
            "repaired",
            "repair",
            [("agent", "pump", False), ("patient", "Mira", False)],
            {},
        ),
        (
            "event",
            "Mira repaired the pump. Leo inspected the engine.",
            "repaired",
            "repair",
            [("agent", "Mira", False), ("patient", "pump", False)],
            {},
        ),
        (
            "negative",
            "Mira did not repair the pump.",
            "repair",
            "repair",
            [("agent", "Mira", False), ("patient", "pump", False)],
            dict(polarity="NEGATIVE"),
        ),
        (
            "hypothetical",
            "Mira might repair the pump.",
            "repair",
            "repair",
            [("agent", "Mira", False), ("patient", "pump", False)],
            dict(modality="POSSIBLE"),
        ),
        (
            "quotation",
            'Mira said "Leo repaired the pump."',
            "repaired",
            "repair",
            [("agent", "Leo", False), ("patient", "pump", False)],
            dict(attribution="REPORTED", quotation="QUOTED"),
        ),
        (
            "coordination",
            "Mira and Leo repaired the pump.",
            "repaired",
            "repair",
            [
                ("agent", "Mira", False),
                ("agent", "Leo", False),
                ("patient", "pump", False),
            ],
            {},
        ),
        (
            "shared",
            "Mira repaired and inspected the pump.",
            "repaired",
            "repair",
            [("agent", "Mira", False), ("patient", "pump", False)],
            {},
        ),
        (
            "ambiguity",
            "Mira and Lena inspected the pump.",
            "inspected",
            "inspect",
            [
                ("agent", "Mira", False),
                ("agent", "Lena", False),
                ("patient", "pump", False),
            ],
            {},
        ),
    ]
    records = []
    start = time.monotonic()
    worker = None
    with AtomSpace(output / "native", RUNTIME) as space:
        with AtomServer(config["atom_socket"], space) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            log = (output / "worker.log").open("w")
            worker = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "perception",
                    "worker",
                    "--config",
                    str(output / "config.json"),
                ],
                cwd=REPO,
                env=dict(os.environ, PYTHONPATH=str(REPO)),
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                ready_limit = time.monotonic() + 90
                while not read_profile(space):
                    if worker.poll() is not None or time.monotonic() > ready_limit:
                        raise RuntimeError("Fixture worker startup")
                    time.sleep(0.05)
                loaded = read_profile(space)

                def ingest(mid, text, context, provenance=None):
                    receipt = enqueue(
                        config,
                        Message(
                            mid,
                            "fixture",
                            "alice",
                            f"2026-12-15T00:00:{len(records):02}Z",
                            text,
                            context,
                            provenance or {},
                        ),
                    )
                    deadline = time.monotonic() + 180
                    while True:
                        store = SQLiteStore(config["database"])
                        job = store.connection.execute(
                            "SELECT status,error FROM jobs WHERE message_id=?", (mid,)
                        ).fetchone()
                        store.close()
                        if job and job["status"] in {"done", "failed", "cancelled"}:
                            break
                        if time.monotonic() > deadline or worker.poll() is not None:
                            raise TimeoutError("Fixture native completion")
                        time.sleep(0.1)
                    result = tool(
                        config,
                        "answers",
                        dict(conversation_id=context),
                        time.monotonic() + 4,
                    )
                    return receipt, dict(job), result

                for context, text, trigger, kind, bindings, qualifiers in cases:
                    mid = "fixture-" + context
                    _, job, result = ingest(mid, text, context)
                    specs = [
                        expected(
                            mid, text, trigger, kind, bindings, context, **qualifiers
                        )
                    ]
                    if context == "event":
                        specs.append(
                            expected(
                                mid,
                                text,
                                "inspected",
                                "inspect",
                                [("agent", "Leo", False), ("patient", "engine", False)],
                                context,
                            )
                        )
                    if context == "shared":
                        specs.append(
                            expected(
                                mid,
                                text,
                                "inspected",
                                "inspect",
                                [("agent", "Mira", False), ("patient", "pump", False)],
                                context,
                            )
                        )
                    checked = check(result, specs)
                    negatives = []
                    if context in {"direction", "reverse"}:
                        wrong = dict(
                            specs[0],
                            bindings=[
                                dict(
                                    b,
                                    role="patient" if b["role"] == "agent" else "agent",
                                )
                                for b in specs[0]["bindings"]
                            ],
                        )
                        negatives.append(not check(result, [wrong])["correct"])
                    if context == "event":
                        negatives.append(
                            not check(
                                result, [dict(specs[0], event=specs[1]["event"])]
                            )["correct"]
                        )
                    if context in {"negative", "hypothetical", "quotation"}:
                        negatives.append(
                            not check(
                                result,
                                [
                                    dict(
                                        specs[0],
                                        polarity="POSITIVE",
                                        modality="ASSERTED",
                                        attribution="DIRECT",
                                        quotation="UNQUOTED",
                                    )
                                ],
                            )["correct"]
                        )
                    records.append(
                        dict(
                            case=context,
                            job=job,
                            expected=specs,
                            actual=result,
                            check=checked,
                            negative_controls=negatives,
                            passed=job["status"] == "done"
                            and checked["correct"]
                            and all(negatives),
                        )
                    )
                prefix = "She repaired it."
                _, job, result = ingest("ambiguous-prefix", prefix, "ambiguity")
                spec = expected(
                    "ambiguous-prefix",
                    prefix,
                    "repaired",
                    "repair",
                    [("agent", "She", False), ("patient", "it", False)],
                    "ambiguity",
                    resolution="UNRESOLVED",
                )
                relevant = [
                    h
                    for h in result["result"]["hypotheses"]
                    if h[0] == "Hypothesis"
                    and h[6] == "ambiguous-prefix"
                    and h[5] == "TENTATIVE_NOT_SUPPORT"
                ]
                checked = check(result, [spec])
                records.append(
                    dict(
                        case="unresolved-prefix",
                        job=job,
                        expected=[spec],
                        actual=result,
                        check=checked,
                        alternatives=len(relevant),
                        passed=checked["correct"] and len(relevant) >= 2,
                    )
                )
                clarification = "Mira repaired the pump."
                _, job, result = ingest(
                    "clarification",
                    clarification,
                    "ambiguity",
                    {"withdraws_message_id": "ambiguous-prefix"},
                )
                spec = expected(
                    "clarification",
                    clarification,
                    "repaired",
                    "repair",
                    [("agent", "Mira", False), ("patient", "pump", False)],
                    "ambiguity",
                )
                checked = check(result, [spec])
                withdrawn = not any(
                    a["message"] == "ambiguous-prefix"
                    for a in result["result"]["answers"]
                )
                records.append(
                    dict(
                        case="explicit-clarification",
                        job=job,
                        expected=[spec],
                        actual=result,
                        check=checked,
                        withdrawn=withdrawn,
                        passed=checked["correct"] and withdrawn,
                    )
                )
                # Invoke native inference before withdrawing its actual source evidence.
                _, job, before = ingest("correction-old", TEXT, "correction")
                event = next(
                    (
                        a["event"]
                        for a in before["result"]["answers"]
                        if a["predicate"] == "predicate:overheat"
                    ),
                    None,
                )
                pln_before = (
                    tool(
                        config,
                        "pln",
                        dict(conversation_id="correction", event_id=event),
                        time.monotonic() + 4,
                    )
                    if event
                    else None
                )
                unrelated = tool(
                    config,
                    "answers",
                    dict(conversation_id="direction"),
                    time.monotonic() + 4,
                )
                _, job, after = ingest(
                    "correction-new",
                    "The mechanic inspected the engine.",
                    "correction",
                    {"withdraws_message_id": "correction-old"},
                )
                pln_after = (
                    tool(
                        config,
                        "pln",
                        dict(conversation_id="correction", event_id=event),
                        time.monotonic() + 4,
                    )
                    if event
                    else None
                )
                same = (
                    tool(
                        config,
                        "answers",
                        dict(conversation_id="direction"),
                        time.monotonic() + 4,
                    )
                    == unrelated
                )
                old_evidence = {
                    e for a in before["result"]["answers"] for e in a["active_evidence"]
                }
                active = {a[1] for a in space.atoms("Active")}
                derived_before = (pln_before or {}).get("result", {})
                derived_after = (pln_after or {}).get("result", {})
                source_groups = {
                    a[4] for a in space.atoms("Support") if a[1] in old_evidence
                }
                derived_withdrawal = derivation_withdrawn(
                    derived_before, derived_after, source_groups
                )
                history = all(
                    any(a[1] == e for a in space.atoms("Evidence"))
                    for e in old_evidence
                )
                records.append(
                    dict(
                        case="authorized-correction",
                        job=job,
                        actual=after,
                        pln_before=pln_before,
                        pln_after=pln_after,
                        withdrawn=not old_evidence & active,
                        unrelated_preserved=same,
                        history_preserved=history,
                        derivation_withdrawn=derived_withdrawal,
                        source_groups=sorted(source_groups),
                        correction_contract="support-source-group-v15.1",
                        passed=not old_evidence & active
                        and same
                        and history
                        and derived_withdrawal,
                    )
                )
                snapshot = sorted(map(canonical, space.atoms()))
                save(output / "atoms.json", space.atoms())
            finally:
                if worker.poll() is None:
                    worker.terminate()
                worker.wait(timeout=15)
                log.close()
                server.shutdown()
                thread.join()
    with AtomSpace(output / "native", RUNTIME) as restarted:
        restart = sorted(map(canonical, restarted.atoms())) == snapshot
    result = dict(
        profile_id=loaded["id"],
        records=records,
        restart_exact=restart,
        seconds=time.monotonic() - start,
        status="PASS" if restart and all(r["passed"] for r in records) else "FAIL",
        scope="Authored configured-worker/query diagnostics; no expected semantic state preinserted; not independent gold",
    )
    save(output / "results.json", result)
    print(
        json.dumps(
            dict(
                status=result["status"],
                cases=[(r["case"], r["passed"]) for r in records],
                restart=restart,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--profile")
    a = p.parse_args()
    fixtures(a.output, a.profile)
