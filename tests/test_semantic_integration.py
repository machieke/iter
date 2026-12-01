import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from perception.contracts import Message
from perception.integration import append_context
from perception.storage import SQLiteStore
from perception.worker import run_worker

ROOT = Path(__file__).resolve().parents[1]


def config_file(tmp_path):
    location = tmp_path / "semantic.json"
    location.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "database": "state.db",
                "encoders": [],
                "budget_seconds": 10,
                "max_operations": 1,
            }
        )
    )
    return location


def test_worker_checkpoint_survives_restart_and_publishes_to_transformation(
    tmp_path, monkeypatch
):
    config = config_file(tmp_path)
    store = SQLiteStore(tmp_path / "state.db")
    for i, text in enumerate(["The Jaguar is here.", "Its engine is overheating."]):
        store.enqueue(
            Message(str(i), "terminal", "alice", "2026-12-01T00:00:00Z", text, "test")
        )
    asyncio.run(run_worker(str(config), once=True))
    first_state = store.load_state("test")
    assert first_state["spans"]
    asyncio.run(run_worker(str(config), once=True))
    assert store.status() == {"done": 2}
    assert len(store.load_state("test")["spans"]) > len(first_state["spans"])
    monkeypatch.setenv("ITER_SEMANTIC_CONFIG", str(config))
    monkeypatch.setenv("ITER_CONVERSATION_ID", "test")
    original = [{"role": "system", "content": "Original prompt"}]
    changed, tools = append_context(original, [])
    assert original[0]["content"] == "Original prompt"
    assert (
        "revisable" in changed[0]["content"] and "probability" in changed[0]["content"]
    )
    store.close()


def test_actual_iter_channel_subprocess_queues_once_and_keeps_return_value(tmp_path):
    # Existing Iter runtime uses system python3. Skip only if its existing dependency is absent.
    interpreter = shutil.which("python3")
    dependency = subprocess.run(
        [interpreter, "-c", "import openai"], capture_output=True
    )
    if dependency.returncode:
        pytest.skip("Existing Iter interpreter lacks openai")
    config = config_file(tmp_path)
    channels = tmp_path / "channels"
    channels.mkdir()
    channel = channels / "fixture.py"
    channel.write_text("def receive():\n    return 'The Jaguar is here.'\n")
    payload, result = tmp_path / "payload.json", tmp_path / "result.json"
    payload.write_text('{"args": [], "kwargs": {}}')
    env = dict(
        os.environ,
        ITER_SEMANTIC_CONFIG=str(config),
        ITER_CONVERSATION_ID="integration",
        ITER_TUI="0",
    )
    process = subprocess.run(
        [
            interpreter,
            str(ROOT / "utils.py"),
            "--invoke",
            str(channel),
            "receive",
            str(result),
            str(payload),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert process.returncode == 0, process.stderr
    assert json.loads(result.read_text()) == {
        "ok": True,
        "result": "The Jaguar is here.",
    }
    store = SQLiteStore(tmp_path / "state.db")
    message, _ = store.claim()
    assert message.content == "The Jaguar is here." and message.channel_id == "fixture"
    assert message.conversation_id == "integration" and store.claim() is None
    store.close()


def test_bad_configuration_does_not_drop_input(tmp_path, monkeypatch, capsys):
    from perception.integration import capture

    monkeypatch.setenv("ITER_SEMANTIC_CONFIG", str(tmp_path / "missing.json"))
    assert capture("test", "important message") is None
    assert "unavailable" in capsys.readouterr().err


def test_dead_worker_lease_is_reclaimed_and_exhaustion_is_visible(tmp_path):
    store = SQLiteStore(tmp_path / "state.db")
    store.enqueue(Message("m", "test", "source", "now", "text", "conversation"))
    _, first = store.claim(lease_seconds=-1)
    _, second = store.claim(lease_seconds=-1)
    assert first != second
    _, third = store.claim(lease_seconds=-1)
    assert store.claim() is None
    assert store.status() == {"failed": 1}
    store.close()


def test_cancelled_pipeline_publishes_cancellation_without_running_an_encoder():
    from perception.context import ConservativeExtractor
    from perception.memory import ConceptMemory
    from perception.pipeline import PerceptionPipeline
    from perception.scheduling import Budget

    async def scenario():
        pipeline = PerceptionPipeline(ConservativeExtractor(), ConceptMemory())
        budget = Budget(10, 5)
        budget.cancelled.set()
        updates = [
            u
            async for u in pipeline.perceive(
                Message("m", "c", "s", "now", "text", "session"), [], budget
            )
        ]
        assert [u.stage for u in updates] == ["cancelled"]
        assert budget.operations == 0
        pipeline.close()

    asyncio.run(scenario())


def test_pln_bridge_validates_calibration_and_preserves_qualifiers(tmp_path):
    from perception.contracts import RelationHypothesis
    from perception.memory import WorkingMemory
    from perception.pln import CommandPLNReasoner
    from perception.scheduling import Budget

    script = tmp_path / "bridge.py"
    script.write_text(
        "import json,sys\np=json.load(sys.stdin)\nassert p['relations'][0]['qualifiers']['negation_present']\nprint(json.dumps({'schema_version':1,'evidence':[]}))\n"
    )
    memory = WorkingMemory()
    hypotheses = memory.activate("span", ["a"])
    relation = RelationHypothesis(
        "r", "m", "span", "reported", "o", {"negation_present": True}, ["m"]
    )

    async def scenario():
        bridge = CommandPLNReasoner(
            [sys.executable, str(script)], ["validated-calibration"]
        )
        assert await bridge.refine(hypotheses, [relation], Budget(5, 1)) == []

    asyncio.run(scenario())


def test_external_task_cancellation_unwinds_after_publishing_update():
    from perception.memory import ConceptMemory
    from perception.pipeline import PerceptionPipeline
    from perception.scheduling import Budget

    class WaitingRunner:
        async def call(self, *args):
            await asyncio.sleep(10)

        def close(self):
            pass

    async def scenario():
        pipeline = PerceptionPipeline(None, ConceptMemory(), runner=WaitingRunner())
        stages = []

        async def consume():
            async for update in pipeline.perceive(
                Message("m", "c", "s", "now", "text", "session"), [], Budget(20, 1)
            ):
                stages.append(update.stage)

        task = asyncio.create_task(consume())
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stages == ["cancelled"]

    asyncio.run(scenario())
