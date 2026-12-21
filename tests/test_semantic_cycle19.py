"""Native reference and immutable admission controls introduced by Cycle 19."""

import json
from types import SimpleNamespace
import pytest
from perception import native_reference as nr
from perception.admission import receipt, expected, fingerprint
from perception.atomspace import AtomSpace, canonical
from perception.contracts import Message
from perception.storage import SQLiteStore
from experiments.semantic.cycle14_runtime import RUNTIME
from experiments.semantic.cycle19_common import configuration
from perception.integrated_profile import load_profile
from perception.integrated_runtime import enqueue, requested_id


def fixture(space, materialized=True):
    source = Message("m", "fixture", "alice", "1", "Lena inspected the engine.", "c")
    target = Message("q", "fixture", "alice", "2", "She repaired the pump.", "c")
    space.apply(
        "initial",
        [
            ["Message", "m", "c", "alice", "1", source.content, 0],
            ["Occurrence", "o", "m", [[0, 4]], "Lena", ["PROPN"]],
            ["Proposal", "v", "EVIDENCE_VERSION", "m", "origin", "ACTIVE_INPUT"],
            ["Active", "v"],
            ["Active", "profile"],
            [
                "Proposal",
                "sp",
                "SOURCE_PROFILE",
                "m",
                ["v", "profile"],
                "OPERATIONAL_NOT_SUPPORT",
            ],
            *(
                [["Referent", "local", "c", "o", "PROVISIONAL_NIL"]]
                if materialized
                else []
            ),
            ["Reference", "o", "local", "OCCURRENCE_LOCAL_ONLY", "m"],
            [
                "Proposal",
                "epoch",
                nr.EPOCH,
                "o",
                canonical(dict(source_version="v", profile="profile", projections=[])),
                "OPERATIONAL_NOT_SUPPORT",
            ],
            ["Active", "epoch"],
        ],
    )
    return SimpleNamespace(
        space=space, profile={"id": "profile"}, version=lambda _: "v"
    ), target


def projection(space, pid, ref):
    data = dict(
        source_version="v",
        profile="profile",
        message="m",
        referent=ref,
        slot=[0, 0],
        assignment="assignment",
        selected_occurrence="selected",
    )
    space.apply(
        pid,
        [
            [
                "Proposal",
                pid,
                nr.PROJECTION,
                "o",
                canonical(data),
                "OPERATIONAL_NOT_SUPPORT",
            ],
            ["Active", pid],
            ["Referent", ref, "c", "selected", "PROVISIONAL_NIL"],
            ["Reference", "o", ref, "ROLE_HEAD_ONLY", "m"],
        ],
    )


def test_native_local_role_coexistence_conflict_stale_and_atomic_guard(tmp_path):
    with AtomSpace(tmp_path / "native", RUNTIME) as space:
        pipe, target = fixture(space)
        local = nr.resolve(pipe, "o", "v", target)
        assert local["status"] == "RESOLVED_LOCAL" and local["referent"] == "local"
        projection(space, "p1", "role")
        role = nr.resolve(pipe, "o", "v", target)
        assert role["status"] == "RESOLVED_ROLE" and role["referent"] == "role"
        projection(space, "p2", "role")
        assert nr.resolve(pipe, "o", "v", target)["status"] == "RESOLVED_ROLE"
        projection(space, "p3", "other")
        assert nr.resolve(pipe, "o", "v", target)["status"] == "CONFLICT"
        space.apply("retire", [], [["Active", "p3"]])
        assert nr.resolve(pipe, "o", "v", target)["referent"] == "role"
        space.apply("change", [], [["Active", "epoch"]])
        with pytest.raises(RuntimeError, match="stale_required_atom"):
            space.apply(
                "prepared", [["Active", "should-not-publish"]], require=role["guards"]
            )
        assert not space.query(["Active", "should-not-publish"])
        assert nr.resolve(pipe, "o", "v", target)["status"] == "MISSING"
        space.apply("withdraw", [], [["Active", "v"]])
        assert nr.resolve(pipe, "o", "v", target)["status"] == "STALE_OR_WITHDRAWN"


def test_missing_native_referent_never_fabricated_and_scope_rejected(tmp_path):
    with AtomSpace(tmp_path / "native", RUNTIME) as space:
        pipe, target = fixture(space, materialized=False)
        assert nr.resolve(pipe, "o", "v", target)["status"] == "MISSING"
        target = Message("q", "fixture", "outsider", "2", "She repaired the pump.", "c")
        assert nr.resolve(pipe, "o", "v", target)["status"] == "STALE_OR_UNAUTHORIZED"


def test_s19_profile_versions_and_unchanged_admission(tmp_path):
    profile = load_profile(configuration(tmp_path, "S19"))
    assert profile["id"].startswith("executed-profile-v19:")
    assert requested_id(configuration(tmp_path, "S19")) == profile["id"]
    assert profile["effective"]["contracts"]["reference"] == "native-reference-v19"
    assert (
        profile["effective"]["contracts"]["admission"]
        == load_profile(configuration(tmp_path, "S18"))["effective"]["contracts"][
            "admission"
        ]
    )


def test_admission_is_exact_durable_payload_not_readiness(tmp_path, monkeypatch):
    monkeypatch.setenv("ITER_RUNTIME_V19", "1")
    cfg = configuration(tmp_path, "R19")
    item = dict(
        message_id="m",
        source_id="alice",
        timestamp="1",
        content="hello",
        conversation_id="c",
    )
    msg = Message(
        **item,
        channel_id="fixture",
        provenance=dict(ingestion="iter-channel-hook-v1", source_identity_known=True),
    )
    store = SQLiteStore(cfg["database"])
    pid = requested_id(cfg)
    assert receipt(store, "m", "c", pid)["status"] == "AWAITING_ADMISSION"
    ack = enqueue(cfg, msg)["admission"]
    assert ack["admitted"] and not ack["semantic_complete"]
    assert ack["fingerprint"] == expected(item, "fixture") == fingerprint(msg)
    assert receipt(store, "m", "c", pid, "wrong")["status"] == "ADMISSION_MISMATCH"
    assert receipt(store, "m", "other", pid)["status"] == "ADMISSION_MISMATCH"
    assert receipt(store, "m", "c", "wrong-profile")["status"] == "ADMISSION_MISMATCH"
    assert enqueue(cfg, msg)["admission"] == ack
    changed = Message(**dict(item, content="changed"), channel_id="fixture")
    with pytest.raises(ValueError, match="immutable"):
        enqueue(cfg, changed)
    assert receipt(store, "m", "c", pid)["fingerprint"] == ack["fingerprint"]
    store.close()


def test_channel_atomic_metadata_handoff_and_duplicate(tmp_path, monkeypatch):
    import os
    import subprocess
    import sys
    from pathlib import Path
    from perception.admission import handoff

    repo = Path(__file__).resolve().parents[1]
    cfg = configuration(tmp_path, "R19")
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")})
    )
    monkeypatch.setenv("ITER_SEMANTIC_CONFIG", str(config))
    monkeypatch.setenv("ITER_RUNTIME_V19", "1")
    monkeypatch.setenv("ITER_RUNTIME_V17", "1")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "channels").mkdir()
    item = dict(
        message_id="old",
        source_id="alice",
        timestamp="1",
        content="Original payload",
        conversation_id="c",
    )
    (tmp_path / "input.json").write_text(json.dumps(item))
    (tmp_path / "channels/fixture.py").write_text("""import json
from pathlib import Path
def receive_with_metadata():
    item=json.loads(Path('input.json').read_text())
    Path('input.json').write_text(json.dumps(dict(item,message_id='later',content='Later payload')))
    return item['content'],{k:v for k,v in item.items() if k!='content'}
""")

    def request(expected_id="old", context="c", channel="fixture"):
        return json.dumps(
            dict(
                tool_calls=[
                    dict(
                        function=dict(
                            name="semantic_atoms",
                            arguments=json.dumps(
                                dict(
                                    action="jobs",
                                    payload=json.dumps(
                                        dict(
                                            required_message=expected_id,
                                            conversation_id=context,
                                            admission_channel=channel,
                                            expected_admission=expected(
                                                item, "fixture"
                                            ),
                                        )
                                    ),
                                )
                            ),
                        )
                    )
                ]
            )
        )

    assert handoff(request()) == "channels/fixture.py"
    assert handoff(request(channel="../fixture")) == ""
    payload = tmp_path / "payload.json"
    payload.write_text("{}")
    subprocess.run(
        [
            sys.executable,
            str(repo / "utils.py"),
            "--invoke",
            "channels/fixture.py",
            "receive",
            str(tmp_path / "result.json"),
            str(payload),
        ],
        env=dict(os.environ, PYTHONPATH=str(repo)),
        check=True,
        timeout=5,
    )
    assert json.loads((tmp_path / "result.json").read_text()) == dict(
        ok=True, result="Original payload"
    )
    store = SQLiteStore(cfg["database"])
    ack = receipt(store, "old", "c", requested_id(cfg), expected(item, "fixture"))
    assert ack["admitted"] and not ack["semantic_complete"]
    assert (
        receipt(store, "later", "c", requested_id(cfg))["status"]
        == "AWAITING_ADMISSION"
    )
    assert handoff(request()) == ""
    assert handoff(request(context="unrelated")) == ""
    store.close()


def test_same_version_projection_reassignment_replay_and_capacity(tmp_path):
    path = tmp_path / "native"
    with AtomSpace(path, RUNTIME) as space:
        pipe, target = fixture(space)
        projection(space, "old-role", "role-a")
        prepared = nr.resolve(pipe, "o", "v", target)
        # Same source version, historical references retained, current pointers change atomically.
        data = dict(source_version="v", profile="profile", projections=["new-role"])
        space.apply(
            "epoch-change",
            [
                [
                    "Proposal",
                    "epoch2",
                    nr.EPOCH,
                    "o",
                    canonical(data),
                    "OPERATIONAL_NOT_SUPPORT",
                ],
                ["Active", "epoch2"],
            ],
            [["Active", "epoch"], ["Active", "old-role"]],
        )
        projection(space, "new-role", "role-b")
        assert nr.resolve(pipe, "o", "v", target)["referent"] == "role-b"
        with pytest.raises(RuntimeError, match="stale_required_atom"):
            space.apply(
                "stale-preparation", [["Active", "bad"]], require=prepared["guards"]
            )
        # Lost acknowledgement is reconciled by transaction identity, then replayed idempotently.
        with pytest.raises(RuntimeError):
            space.apply("uncertain", [["Active", "recovered"]], fault="after-journal")
    with AtomSpace(path, RUNTIME) as space:
        pipe = SimpleNamespace(
            space=space, profile={"id": "profile"}, version=lambda _: "v"
        )
        assert nr.resolve(pipe, "o", "v", target)["referent"] == "role-b"
        space.apply("uncertain", [["Active", "recovered"]])
        assert len(space.query(["Active", "recovered"])) == 1
        assert not space.atoms("Support")
        for i in range(17):
            projection(space, "over" + str(i), "role-b")
        assert nr.resolve(pipe, "o", "v", target)["status"] == "CAPACITY"


def test_delivered_readiness_rejects_wrong_admission_payload_or_version(monkeypatch):
    from perception.answer_workflow import Delivery

    monkeypatch.setenv("ITER_RUNTIME_V19", "1")
    d = Delivery(dict(conversation_id="c"), "m")
    d.expected_admission = "exact"
    value = dict(
        jobs=[dict(job_id="m", status="done", source_version="v")],
        readiness=dict(contract="semantic-readiness-v18", ready=True),
        admission=dict(
            contract="channel-admission-v19",
            admitted=True,
            message="m",
            fingerprint="wrong",
            source_version="v",
        ),
    )
    assert not d.progress(json.dumps(dict(result=value)))
    assert d.failure == "Admission acknowledgement mismatch"
    value["admission"]["fingerprint"] = "exact"
    assert d.progress(json.dumps(dict(result=value)))
    value["admission"]["source_version"] = "old"
    assert not d.progress(json.dumps(dict(result=value)))
    del value["admission"]
    assert not d.progress(json.dumps(dict(result=value)))


def test_v19_actual_tool_errors_and_admission_precede_wait(tmp_path, monkeypatch):
    import threading
    import time
    from perception.atom_service import AtomServer
    from perception.integrated_profile import publish_profile
    from tools.semantic_atoms import run

    cfg = configuration(tmp_path, "S19")
    path = tmp_path / "config.json"
    path.write_text(json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")}))
    monkeypatch.setenv("ITER_SEMANTIC_CONFIG", str(path))
    monkeypatch.setenv("ITER_RUNTIME_V18", "1")
    monkeypatch.setenv("ITER_RUNTIME_V19", "1")
    with AtomSpace(tmp_path / "native", RUNTIME) as space:
        publish_profile(space, load_profile(cfg))
        with AtomServer(cfg["atom_socket"], space) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                began = time.monotonic()
                text = run(
                    "jobs",
                    json.dumps(
                        dict(
                            conversation_id="c",
                            required_message="absent",
                            wait_seconds=3,
                        )
                    ),
                )
                value = json.loads(text)["result"]
                assert value["admission"]["status"] == "AWAITING_ADMISSION"
                assert not value["readiness"]["ready"] and time.monotonic() - began < 1
                for options in [
                    dict(conversation_id="c", mode="invalid"),
                    dict(conversation_id="c", unexpected="x" * 10000),
                ]:
                    text = run("answers", json.dumps(options))
                    assert (
                        len(text) <= 5000
                        and json.loads(text)["status"] == "QUERY_REJECTED"
                    )
            finally:
                server.shutdown()
                thread.join()


def test_legacy_mutable_metadata_cannot_claim_authenticated_admission(
    tmp_path, monkeypatch
):
    import os
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    cfg = configuration(tmp_path, "R19")
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")})
    )
    monkeypatch.setenv("ITER_SEMANTIC_CONFIG", str(config))
    monkeypatch.setenv("ITER_RUNTIME_V19", "1")
    monkeypatch.setenv("ITER_RUNTIME_V17", "1")
    (tmp_path / "channels").mkdir()
    (tmp_path / "channels/fixture.py").write_text(
        "def receive():\n    return 'original'\ndef perception_metadata():\n    return dict(message_id='later',source_id='alice',timestamp='1',conversation_id='c')\n"
    )
    (tmp_path / "payload.json").write_text("{}")
    subprocess.run(
        [
            sys.executable,
            str(repo / "utils.py"),
            "--invoke",
            "channels/fixture.py",
            "receive",
            "result.json",
            "payload.json",
        ],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=str(repo)),
        check=True,
        timeout=5,
    )
    store = SQLiteStore(cfg["database"])
    rows = [
        json.loads(r[0])
        for r in store.connection.execute("SELECT payload FROM messages")
    ]
    assert len(rows) == 1 and rows[0]["content"] == "original"
    assert (
        rows[0]["message_id"] != "later"
        and not rows[0]["provenance"]["source_identity_known"]
    )
    store.close()
