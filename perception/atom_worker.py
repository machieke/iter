"""Opt-in stage worker: SQLite owns scheduling; PeTTa owns semantic state."""

from __future__ import annotations

import asyncio
import fcntl
import json
import time

from .atom_pipeline import AtomPipeline, seed_atoms
from .atom_service import AtomClient
from .contracts import Message, uid
from .integration import config_path
from .scheduling import Budget, BudgetExhausted, priority
from .storage import SQLiteStore


def claim_priority(store, pipeline, config, turn, lease_seconds):
    """Fair bounded priority across contexts; FIFO within each conversation."""
    if config.get("cycle12") or config.get("cycle13"):
        return claim_registration(store, pipeline, config, lease_seconds)
    connection = store.connection
    connection.execute("BEGIN IMMEDIATE")
    try:
        if (
            config.get("cycle10")
            or config.get("cycle11")
            or (config.get("cycle12") or config.get("cycle13"))
        ):
            cursor = connection.execute(
                "SELECT value FROM metadata WHERE key='atom_dispatches'"
            ).fetchone()
            turn = int(cursor[0]) if cursor else 0
        fifo = config.get("policy", "fifo") == "fifo" or turn % 4 == 0
        connection.execute(
            "UPDATE jobs SET status='failed',error='retry limit after worker interruption' "
            "WHERE status='running' AND lease_until<? AND attempts>=3",
            (time.time(),),
        )
        rows = connection.execute(
            "SELECT m.payload,m.seq,j.attempts FROM messages m JOIN jobs j ON m.id=j.message_id "
            "WHERE (j.status='pending' OR (j.status='running' AND j.lease_until<?)) "
            "AND j.attempts<3 AND NOT EXISTS (SELECT 1 FROM messages earlier JOIN jobs ej ON earlier.id=ej.message_id "
            "WHERE earlier.conversation=m.conversation AND earlier.seq<m.seq AND ej.status IN ('pending','running')) "
            "ORDER BY m.seq LIMIT 64",
            (time.time(),),
        ).fetchall()
        candidates, seen = [], set()
        indicators = pipeline.space.atoms("Indicator") if not fifo else []
        dependencies = pipeline.space.atoms("DependsOn") if not fifo else []
        message_context = (
            {a[1]: a[2] for a in pipeline.space.atoms("Message")} if not fifo else {}
        )
        for row in rows:
            message = Message(**json.loads(row["payload"]))
            if message.conversation_id in seen:
                continue
            seen.add(message.conversation_id)
            uncertainty = sum(
                a[3] in {"YES", "UNKNOWN"}
                and message_context.get(a[4]) == message.conversation_id
                for a in indicators
            )
            contradiction = int(
                any(
                    w in message.content.casefold()
                    for w in ("actually", "correction", "disagree")
                )
            )
            relevance = float(
                config.get("relevance", {}).get(message.conversation_id, 1.0)
            )
            # Heuristic utility, explicitly not a learned/calibrated estimate.
            score = (
                0
                if fifo
                else priority(
                    1 + min(8, uncertainty) + 2 * contradiction,
                    relevance,
                    max(1, len(message.content) / 100) + min(8, len(dependencies)) / 8,
                )
            )
            if not fifo and config.get("policy") == "graph":
                from .context_attention import context_priority

                score += context_priority(pipeline.space, message.conversation_id)
            if not fifo and config.get("policy") == "event":
                from .composition import event_priority

                score += event_priority(pipeline.space, message.conversation_id)
            candidates.append((-score, row["seq"], message))
        if not candidates:
            connection.commit()
            return None
        message = min(candidates, key=lambda x: x[:2])[2]
        token = uid("lease")
        connection.execute(
            "UPDATE jobs SET status='running',attempts=attempts+1,lease_until=?,lease_token=? WHERE message_id=?",
            (time.time() + lease_seconds, token, message.message_id),
        )
        if (
            config.get("cycle10")
            or config.get("cycle11")
            or (config.get("cycle12") or config.get("cycle13"))
        ):
            connection.execute(
                "INSERT OR REPLACE INTO metadata(key,value) VALUES ('atom_dispatches',?)",
                (str(turn + 1),),
            )
        connection.commit()
        return message, token
    except BaseException:
        connection.rollback()
        raise


def claim_registration(store, pipeline, config, lease_seconds):
    """Register new ingress before refinement; every fourth dispatch serves oldest work."""
    connection = store.connection
    connection.execute("BEGIN IMMEDIATE")
    try:
        cursor = connection.execute(
            "SELECT value FROM metadata WHERE key='atom_dispatches'"
        ).fetchone()
        turn = int(cursor[0]) if cursor else 0
        connection.execute(
            "UPDATE jobs SET status='failed',error='retry limit after worker interruption' WHERE status='running' AND lease_until<? AND attempts>=3",
            (time.time(),),
        )
        order = (
            "m.seq"
            if turn % 4 == 0
            else "CASE WHEN EXISTS (SELECT 1 FROM metadata x WHERE x.key='registered:'||m.id) THEN 1 ELSE 0 END,m.seq"
        )
        rows = connection.execute(
            "SELECT m.payload,m.seq,j.attempts FROM messages m JOIN jobs j ON m.id=j.message_id WHERE (j.status='pending' OR (j.status='running' AND j.lease_until<?)) AND j.attempts<3 ORDER BY "
            + order
            + " LIMIT 64",
            (time.time(),),
        ).fetchall()
        if not rows:
            connection.commit()
            return None
        selected = rows[0]
        if turn % 4 and config.get("policy") in {"task", "priority"}:
            from .atomspace import variable as V

            requested = set(
                pipeline.space.query(
                    [
                        ",",
                        [
                            "Proposal",
                            V("p"),
                            "REFINEMENT_REQUEST",
                            V("o"),
                            V("c"),
                            "REQUESTED",
                        ],
                        ["Occurrence", V("o"), V("m"), V("s"), V("t"), V("x")],
                    ],
                    V("m"),
                    100000,
                )
            )
            # New ingress retains priority; target requests rank registered work only.
            if connection.execute(
                "SELECT 1 FROM metadata WHERE key=?",
                ("registered:" + json.loads(selected["payload"])["message_id"],),
            ).fetchone():
                selected = next(
                    (
                        r
                        for r in rows
                        if json.loads(r["payload"])["message_id"] in requested
                    ),
                    selected,
                )
        message = Message(**json.loads(selected["payload"]))
        token = uid("lease")
        connection.execute(
            "UPDATE jobs SET status='running',attempts=attempts+1,lease_until=?,lease_token=? WHERE message_id=?",
            (time.time() + lease_seconds, token, message.message_id),
        )
        connection.execute(
            "INSERT OR REPLACE INTO metadata(key,value) VALUES ('atom_dispatches',?)",
            (str(turn + 1),),
        )
        connection.commit()
        return message, token
    except BaseException:
        connection.rollback()
        raise


def defer(store, message_id, token):
    with store.connection:
        result = store.connection.execute(
            "UPDATE jobs SET status='pending',attempts=MAX(0,attempts-1),lease_until=0,lease_token=NULL "
            "WHERE message_id=? AND lease_token=? AND status='running'",
            (message_id, token),
        )
        if result.rowcount != 1:
            raise ValueError("Lost job lease while suspending")


async def run_atom_worker(config, once=False):
    options = config["atomspace"]
    if options.get("cycle14"):
        from .integrated_runtime import run_worker

        return await run_worker(config, once)
    if options.get("policy", "fifo") not in {
        "fifo",
        "priority",
        "graph",
        "event",
        "task",
        "random",
        "local",
    }:
        raise ValueError("Unknown atom worker policy")
    if options.get("policy") == "event" and not (
        options.get("cycle11") or (options.get("cycle12") or options.get("cycle13"))
    ):
        raise ValueError("Event policy requires opt-in Cycle 11")
    database = config_path(config, "database", ".semantic/state.sqlite3")
    database.parent.mkdir(parents=True, exist_ok=True)
    lock = open(str(database) + ".worker.lock", "a")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        client = AtomClient(config_path(config, "atom_socket"))
        client.apply("contextual-seeds-v1", seed_atoms())
        pipeline_class = AtomPipeline
        extra = {}
        if (
            options.get("cycle10", False)
            or options.get("cycle11", False)
            or (options.get("cycle12", False) or options.get("cycle13", False))
        ):
            from .contextual import ContextPipeline

            pipeline_class = ContextPipeline
            extra = {
                k: options[k]
                for k in (
                    "selection",
                    "span_budget",
                    "recognition",
                    "discovery",
                    "coreference",
                )
                if k in options
            }
        if options.get("cycle11", False):
            from .composition import CompositionalPipeline

            pipeline_class = CompositionalPipeline
            extra.update(
                {k: options[k] for k in ("identity_policy", "roles") if k in options}
            )
        if options.get("cycle12", False) or options.get("cycle13", False):
            from .lazy_grounding import LazyPipeline

            pipeline_class = LazyPipeline
            extra = {
                k: options[k]
                for k in (
                    "selection",
                    "span_budget",
                    "identity_policy",
                    "antecedent_limit",
                    "relation_policy",
                    "top_k",
                    "policy",
                )
                if k in options
            }
        if options.get("cycle13"):
            from .joint_grounding import JointPipeline

            pipeline_class = JointPipeline
            extra.update(
                {
                    k: options[k]
                    for k in (
                        "selector",
                        "use_priors",
                        "predicate_model",
                        "predicate_features",
                        "selected_budget",
                        "selection_factor",
                        "selection_model",
                        "composition",
                        "neighborhood_budget",
                    )
                    if k in options
                }
            )
        pipeline = pipeline_class(
            client,
            mode=options.get("mode", "hierarchical"),
            feedback=options.get("feedback", True),
            **extra,
        )
        encoder_config = options.get("encoder")
        if encoder_config:
            from .late_chunking import ContextEncoder

            encoder_class = ContextEncoder
            if encoder_config.get("relation_scorer"):
                from .relation_encoder import RelationEncoder

                encoder_class = RelationEncoder
                if options.get("cycle11"):
                    from .event_relation_encoder import EventRelationEncoder

                    encoder_class = EventRelationEncoder
            if options.get("cycle12") or options.get("cycle13"):
                from .lazy_encoder import LazyContextEncoder

                encoder_class = LazyContextEncoder
            pipeline.encoder = encoder_class(**encoder_config)
        if (options.get("cycle12") or options.get("cycle13")) and options.get(
            "learned_coreference"
        ):
            from .learned_coreference import FastCorefEvidence

            resolver = options["learned_coreference"]
            pipeline.resolver = FastCorefEvidence(
                resolver["path"], resolver["resource_root"]
            )
        seconds = float(config.get("budget_seconds", 30))
        operations = int(config.get("max_operations", 5))
        if operations < 1:
            raise ValueError("Worker requires at least one stage operation")
        store = SQLiteStore(database)
        try:
            turn = 0
            while True:
                claimed = claim_priority(store, pipeline, options, turn, seconds + 45)
                if claimed is None:
                    if once:
                        return
                    await asyncio.sleep(0.2)
                    continue
                message, token = claimed
                turn += 1
                try:
                    if (
                        options.get("cycle12") or options.get("cycle13")
                    ) and not store.connection.execute(
                        "SELECT 1 FROM metadata WHERE key=?",
                        ("registered:" + message.message_id,),
                    ).fetchone():
                        receipt = pipeline.register(message, Budget(seconds, 0))
                        with store.connection:
                            store.connection.execute(
                                "INSERT OR REPLACE INTO metadata(key,value) VALUES (?,?)",
                                (
                                    "registered:" + message.message_id,
                                    json.dumps(
                                        dict(
                                            native_version=receipt["version"],
                                            operational_receipt_only=True,
                                        )
                                    ),
                                ),
                            )
                        defer(store, message.message_id, token)
                        print(
                            json.dumps(
                                dict(message=message.message_id, registration=receipt)
                            ),
                            flush=True,
                        )
                        if once:
                            return
                        continue
                    receipts = pipeline.run(
                        message,
                        Budget(seconds, operations),
                        int(options.get("max_stage", 4)),
                    )
                    if (
                        options.get("cycle12") or options.get("cycle13")
                    ) and pipeline.work(message.message_id):
                        defer(store, message.message_id, token)
                    else:
                        store.finish(message.message_id, token)
                    # Operational receipts only; semantic readback always queries native atoms.
                    print(
                        json.dumps(dict(message=message.message_id, stages=receipts)),
                        flush=True,
                    )
                except (BudgetExhausted, asyncio.CancelledError) as error:
                    defer(store, message.message_id, token)
                    if isinstance(error, asyncio.CancelledError):
                        raise
                    await asyncio.sleep(0.01)
                except Exception as error:
                    store.finish(
                        message.message_id,
                        token,
                        type(error).__name__ + ": " + str(error),
                    )
                if once:
                    return
        finally:
            store.close()
    finally:
        lock.close()
