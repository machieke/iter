"""Runtime snapshot/guard and fresh dynamic invocation risks introduced in Cycle 17."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from perception.atomspace import AtomSpace, variable as V
from perception.operation_reads import ReadView, operation_reads
from experiments.semantic.cycle14_runtime import RUNTIME


def test_operation_snapshot_stale_guard_and_uncertain_write_clear(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("ITER_RUNTIME_V17", "1")
    with AtomSpace(tmp_path / "native", RUNTIME) as owner:
        old = ["Proposal", "v1", "EVIDENCE_VERSION", "m", "origin", "ACTIVE_INPUT"]
        new = ["Proposal", "v2", "EVIDENCE_VERSION", "m", "correction", "ACTIVE_INPUT"]
        owner.apply("initial", [old, ["Active", "v1"]])
        pipeline = SimpleNamespace(space=owner)
        message = SimpleNamespace(message_id="m", conversation_id="c")
        pattern = [
            ",",
            ["Proposal", V("v"), "EVIDENCE_VERSION", "m", V("p"), "ACTIVE_INPUT"],
            ["Active", V("v")],
        ]
        with operation_reads(
            pipeline, message, ["Work", "o", "v1", "compose", "contract", 0]
        ):
            assert pipeline.space.query(pattern, V("v"), 100000) == ["v1"]
            owner.apply("correction", [new, ["Active", "v2"]], [["Active", "v1"]])
            with pytest.raises(RuntimeError, match="stale_required_atom"):
                pipeline.space.apply(
                    "stale", [["Active", "bad"]], require=[["Active", "v1"]]
                )
            assert pipeline.space.query(pattern, V("v"), 100000) == ["v2"]
        assert pipeline.space is owner
        query = dict(pattern=["Active", V("v")], template=V("v"), limit=100)
        view = ReadView(owner, [query], owner.read_batch([query]))
        original = owner.apply

        def lost(*args, **kwargs):
            original(*args, **kwargs)
            raise RuntimeError("lost acknowledgement")

        monkeypatch.setattr(owner, "apply", lost)
        with pytest.raises(RuntimeError, match="lost acknowledgement"):
            view.apply("uncertain", [["Active", "v3"]])
        assert "v3" in view.query(**query)
        assert not owner.query(["Active", "bad"])
        with pytest.raises(ValueError, match="READ_BATCH_CAPACITY"):
            owner.read_batch([query] * 17)
        with pytest.raises(ValueError, match="READ_BATCH_CONTRACT"):
            owner.read_batch([dict(query, add=[["Active", "bad"]])])
    with AtomSpace(tmp_path / "native", RUNTIME) as reopened:
        assert reopened.query(["Active", "v3"]) == [["Active", "v3"]]
        assert reopened.query(["Active", "v1"]) == []


def test_dynamic_source_reload_same_timestamp_errors_and_recreation(tmp_path):
    helper = tmp_path / "tool.py"
    payload = tmp_path / "payload.json"
    result = tmp_path / "result.json"
    payload.write_text('{"args":[],"kwargs":{}}')
    env = dict(os.environ, ITER_RUNTIME_V17="1")

    def invoke(action="__tool_metadata__"):
        result.unlink(missing_ok=True)
        p = subprocess.run(
            [
                sys.executable,
                str(Path("utils.py").resolve()),
                "--invoke",
                str(helper),
                action,
                str(result),
                str(payload),
            ],
            env=env,
            capture_output=True,
            timeout=5,
        )
        assert p.returncode == 0, p.stderr
        return json.loads(result.read_text())

    helper.write_text('DESCRIPTION="one"\ndef run(first=1):return first\n')
    stamp = helper.stat().st_mtime_ns
    assert invoke()["result"] == {"description": "one", "parameters": ["first"]}
    helper.write_text('DESCRIPTION="two"\ndef run(other=2):return other\n')
    os.utime(helper, ns=(stamp, stamp))
    assert invoke()["result"] == {"description": "two", "parameters": ["other"]}
    helper.rename(tmp_path / "renamed.py")
    assert not invoke()["ok"]
    helper.write_text(
        'DESCRIPTION="new"\ndef run():raise ValueError("expected failure")\n'
    )
    assert invoke()["result"]["description"] == "new"
    assert "expected failure" in invoke("run")["error"]
    payload.write_text("not json")
    assert not invoke()["ok"]
