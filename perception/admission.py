"""Bounded durable admission receipts; admission never certifies semantics."""

import json
import time
from pathlib import Path

from .atomspace import identity
from .contracts import Message, record
from .registration_lattice import source_version

CONTRACT = "channel-admission-v19"


def fingerprint(message):
    return identity(CONTRACT, record(message))


def expected(item, channel):
    """Fingerprint the caller's submitted payload with normal capture provenance."""
    value = dict(item)
    value["channel_id"] = channel
    value["provenance"] = dict(
        value.get("provenance", {}),
        ingestion="iter-channel-hook-v1",
        source_identity_known=bool(value.get("source_id")),
    )
    return fingerprint(Message(**value))


def receipt(store, message_id, context, profile, expected_fingerprint=None):
    row = store.connection.execute(
        "SELECT m.payload,a.value FROM messages m LEFT JOIN metadata a ON a.key='arrival:'||m.id WHERE m.id=?",
        (message_id,),
    ).fetchone()
    result = dict(
        contract=CONTRACT,
        message=message_id,
        admitted=False,
        status="AWAITING_ADMISSION",
        semantic_complete=False,
    )
    if row is None:
        return result
    message = Message(**json.loads(row[0]))
    arrival = json.loads(row[1]) if row[1] else {}
    actual = fingerprint(message)
    result.update(
        fingerprint=actual,
        source_version=source_version(message),
        conversation=message.conversation_id,
        profile_id=arrival.get("profile_id"),
    )
    if (
        message.conversation_id != context
        or arrival.get("profile_id") != profile
        or expected_fingerprint is not None
        and actual != expected_fingerprint
    ):
        result["status"] = "ADMISSION_MISMATCH"
    else:
        result.update(status="ADMITTED", admitted=True)
    return result


def handoff(message):
    """At most one declared channel intake, only for a not-yet-admitted target."""
    from .integration import config_path, load_config
    from .integrated_runtime import requested_id, trace
    from .storage import SQLiteStore

    began = time.monotonic()
    config = load_config()
    if config is None:
        return ""
    value = json.loads(str(message))
    for call in value.get("tool_calls", [])[:10]:
        function = call.get("function", {})
        if function.get("name") != "semantic_atoms":
            continue
        arguments = json.loads(function.get("arguments", "{}"))
        if arguments.get("action") not in {"jobs", "refine"}:
            continue
        options = json.loads(arguments.get("payload", "{}"))
        target = options.get("required_message")
        channel = options.get("admission_channel")
        if not target or not isinstance(channel, str) or not channel.isidentifier():
            continue
        path = Path("channels") / (channel + ".py")
        if not path.is_file():
            continue
        store = SQLiteStore(config_path(config, "database"), timeout=0.1)
        try:
            ack = receipt(
                store,
                target,
                options.get("conversation_id"),
                requested_id(config),
                options.get("expected_admission"),
            )
        finally:
            store.close()
        trace(
            config,
            phase="channel_handoff",
            message=target,
            channel=channel,
            admission_status=ack["status"],
            intake=ack["status"] == "AWAITING_ADMISSION",
            seconds=time.monotonic() - began,
        )
        if ack["status"] == "AWAITING_ADMISSION":
            return str(path)
    return ""
