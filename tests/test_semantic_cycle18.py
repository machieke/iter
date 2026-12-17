"""Protocol and admission risks introduced by Cycle 18; authored controls only."""

import json
import threading
import time

import pytest
from perception.answer_transport import AnswerConsumer, encoded
from perception.answer_workflow import Delivery, Lifecycle, Workflow
from perception.atomspace import AtomSpace
from perception.contracts import Message
from perception.integrated_profile import load_profile, publish_profile
from perception.readiness import classify, wait
from perception.storage import SQLiteStore
from experiments.semantic.cycle14_oracles import serialize
from experiments.semantic.cycle14_runtime import RUNTIME
from experiments.semantic.cycle18_common import configuration


def test_sql_done_native_pending_waits_without_holding_owner_lock(tmp_path):
    store = SQLiteStore(tmp_path / "queue.sqlite3")
    msg = Message("m", "fixture", "author", "0", "She repaired the pump.", "c")
    store.enqueue(msg)
    with store.connection:
        store.connection.execute("UPDATE jobs SET status='done'")
    work = ["Work", "o", "v", "revise-context", "contract", 0]
    with AtomSpace(tmp_path / "native", RUNTIME) as space:
        space.apply(
            "fixture",
            [
                ["Message", "m", "c", "author", "0", msg.content, 0],
                ["Occurrence", "o", "m", [[0, 3]], "She", ["PRON"]],
                ["Proposal", "cv", "CONTEXT_VERSION", "c", [], "ACTIVE_INPUT"],
                ["Active", "cv"],
                ["Active", "profile"],
                ["Proposal", "v", "EVIDENCE_VERSION", "m", "origin", "ACTIVE_INPUT"],
                ["Active", "v"],
                [
                    "Proposal",
                    "sp",
                    "SOURCE_PROFILE",
                    "m",
                    ["v", "profile"],
                    "OPERATIONAL_NOT_SUPPORT",
                ],
                work,
            ],
        )

        def finish():
            time.sleep(0.12)
            space.apply("finish-revision", [], [work])

        t = threading.Thread(target=finish)
        t.start()
        began = time.monotonic()
        rows, pending, receipt = wait(
            store,
            space,
            "c",
            dict(id="profile"),
            dict(wait_seconds=1, required_message="m"),
            began + 4,
        )
        t.join()
        assert receipt["ready"] and not pending and receipt["probes"] >= 2
        assert 0.12 <= time.monotonic() - began < 2
        assert rows[0]["status"] == "done"
        with store.connection:
            store.connection.execute("UPDATE jobs SET status='failed'")
        assert (
            wait(
                store,
                space,
                "c",
                dict(id="profile"),
                dict(wait_seconds=3),
                time.monotonic() + 4,
            )[2]["status"]
            == "FAILED"
        )
    store.close()


def test_readiness_omission_failure_cancellation_and_version_controls():
    jobs = [
        dict(job_id="new", status="done", source_version="v2"),
        dict(job_id="old", status="cancelled", source_version="v1"),
    ]
    assert classify(jobs, [], required_message="new")["ready"]
    assert not classify(jobs, [], required_message="old")["ready"]
    assert not classify(jobs, [], omitted=1)["ready"]
    assert not classify(jobs, [], coherent=False)["ready"]
    assert not classify(jobs, [], expected_versions={"new": "v1"})["ready"]
    assert not classify(jobs, [], profile_matches=False)["ready"]
    jobs[0]["status"] = "failed"
    assert classify(jobs, [])["status"] == "FAILED"


def test_actual_escaped_pages_report_exact_cost_and_restart_rejects_cursor(tmp_path):
    profile = load_profile(configuration(tmp_path))
    words = [f'participant{i}é😀\\"~0' for i in range(40)]
    text = "repair " + " ".join(words)
    msg = Message("m", "fixture", "author", "0", text, "c")
    labels = dict(
        events=[
            dict(
                trigger=[0, 6],
                arguments=[
                    dict(head=[text.index(w), text.index(w) + len(w)], role="ARG0")
                    for w in words
                ],
            )
        ]
    )
    with AtomSpace(tmp_path / "native", RUNTIME) as space:
        publish_profile(space, profile)
        serialize(space, msg, labels)
        before = space.atoms()
        reader = AnswerConsumer()
        pages = []
        options = dict(conversation_id="c", page_cost=True)
        for _ in range(64):
            page = space.answer_page(options)
            pages.append(page)
            assert len(encoded(page)) <= 5000
            reader.accept(encoded(page))
            if reader.current:
                break
            options.update(
                cursor=reader.verification_cursor
                if reader.done
                else reader.next_cursor,
                verify=reader.done,
            )
        assert reader.current and len(pages) > 3
        assert [p["page_cost"]["remaining"] for p in pages[:-1]] == list(
            reversed(range(len(pages) - 1))
        )
        assert space.atoms() == before
        cursor = reader.verification_cursor
    with AtomSpace(tmp_path / "native", RUNTIME) as space:
        assert (
            space.answer_page(
                dict(conversation_id="c", cursor=cursor, verify=True, page_cost=True)
            )["status"]
            == "STALE_CURSOR"
        )


def test_final_send_reservation_and_pending_fresh_snapshot_are_explicit():
    workflow = Workflow(
        [dict(action="jobs", wait=True), dict(action="answers"), dict(action="send")],
        dict(conversation_id="c"),
        "m",
        call_cap=2,
    )
    call, _, _ = workflow.next()
    value = dict(
        result=dict(
            jobs=[dict(job_id="m", status="running")],
            readiness=dict(
                contract="semantic-readiness-v18", ready=False, status="INCOMPLETE"
            ),
        )
    )
    workflow.receive(
        dict(
            messages=[
                dict(role="tool", tool_call_id=call["id"], content=json.dumps(value))
            ]
        ),
        1,
    )
    _, name, args = workflow.next()
    terminal = json.loads(args["content"])
    assert (
        name == "send"
        and terminal["final"]
        and terminal["status"] == "INCOMPLETE"
        and terminal["mandatory_remaining"] == 2
    )
    assert terminal["resume"]["revalidation_required"]
    d = Delivery(dict(conversation_id="c"), "m")
    d.reader.current = True
    d.reader.semantic_complete = False
    assert d.terminal(True)["status"] == "INCOMPLETE"
    with pytest.raises(ValueError, match="evaluation labels"):
        Lifecycle([dict(input={}, query={}, expected=[])])


def test_pinned_parser_exposed_long_inventories_and_scope_boundaries():
    from perception.contextual_admission import subject
    from perception.registration_lattice import RegistrationLattice
    from experiments.semantic.cycle17_fixtures import make_case

    parser = RegistrationLattice("high-recall", 512)
    for variant in [False, True]:
        case = make_case("original-withdrawal", variant)
        row = case["messages"][0]
        msg = Message(
            row["id"],
            "fixture",
            "alice",
            row["timestamp"],
            row["text"],
            case["context"],
        )
        doc, rows, _, _ = parser.extract(msg)
        names = [t for t in doc if t.pos_ == "PROPN"]
        assert len(names) == 17
        assert all(subject(t, "she") == (True, True) for t in names)
        assert all(
            any(r["components"] == [[t.idx, t.idx + len(t.text)]] for r in rows)
            for t in names
        )
        assert not subject(
            next(t for t in doc if t.text in {"engine", "motor"}), "she"
        )[0]


def test_ancestry_cycle_and_declared_depth_are_incomplete():
    from types import SimpleNamespace
    from perception.contextual_admission import subject, ANCESTRY_LIMIT

    doc = SimpleNamespace(text="a " * (ANCESTRY_LIMIT + 3))
    nodes = [
        SimpleNamespace(
            i=i,
            idx=i * 2,
            text="a",
            dep_="conj",
            pos_="PROPN",
            ent_type_="PERSON",
            doc=doc,
            sent=SimpleNamespace(start=0),
        )
        for i in range(ANCESTRY_LIMIT + 2)
    ]
    for i, t in enumerate(nodes):
        t.head = nodes[min(i + 1, len(nodes) - 1)]
    nodes[-1].dep_ = "nsubj"
    assert subject(nodes[0], "she") == (False, False)
    assert subject(nodes[1], "she") == (True, True)
    nodes[1].head = nodes[0]
    assert subject(nodes[0], "she") == (False, False)


def test_final_send_time_is_reserved_without_claiming_completion():
    flow = Workflow(
        [dict(action="jobs"), dict(action="answers"), dict(action="send")],
        dict(conversation_id="c"),
        "m",
    )
    flow.elapsed = 236
    _, action, args = flow.next()
    terminal = json.loads(args["content"])
    assert action == "send" and terminal["final"]
    assert terminal["status"] == "INCOMPLETE" and terminal["mandatory_remaining"] == 3


def test_current_protocol_receipt_cannot_replace_required_target_readiness():
    from perception.answer_transport import pack_document

    view = dict(manifest=dict(required_records=[]), records={})
    fragment = pack_document(view)
    page = dict(
        contract="native-answers-v16",
        status="PAGE",
        snapshot="snapshot",
        offset=0,
        total_chars=len(fragment),
        complete=True,
        fragment=fragment,
        next_cursor=None,
        verification_cursor="snapshot:" + str(len(fragment)),
        page_cost=dict(version=18, bounded=True, remaining=0, verification=1),
    )
    d = Delivery(dict(conversation_id="c"), "required")
    assert d.accept(encoded(page)) is None
    current = dict(
        contract="native-answers-v16",
        status="CURRENT",
        snapshot="snapshot",
        complete=True,
        semantic_complete=True,
        readiness_revision="semantic-readiness-v18:revision",
    )
    assert d.accept(encoded(current)) is None
    assert not d.reader.semantic_complete
    d.jobs["required"] = "done"
    missing = dict(current)
    missing.pop("readiness_revision")
    assert d.accept(encoded(missing)) is None
    assert not d.reader.semantic_complete
    assert d.accept(encoded(current)) == view
    assert d.terminal(True)["status"] == "CURRENT_COMPLETE"
    for changed in [
        dict(version=18, bounded=False, remaining=0, verification=1),
        dict(version=18, bounded=True, remaining=1, verification=1),
    ]:
        with pytest.raises(ValueError, match="[Pp]age.cost"):
            AnswerConsumer().accept(encoded(dict(page, page_cost=changed)))
