"""Two frozen actual-main journeys; bounded consumer uses returned pages only."""

import json

from perception.answer_transport import AnswerConsumer
from perception.contracts import Message
from perception.registration_lattice import source_version
from .cycle16_fixtures import event
from .cycle16_check import check, semantic_answers
from .cycle4_corpus import save


def plan(scenario):
    if scenario == "journey-shared":
        first = "Mira repaired and inspected the pump."
        second = "Mira and Lena inspected the engine. She repaired the pump."
        third = 'By "she", I meant Mira.'
        initial = [
            event("journey-1", first, v, k, [("agent", "Mira"), ("patient", "pump")])
            for v, k in [("repaired", "repair"), ("inspected", "inspect")]
        ]
        ambiguous = [
            event(
                "journey-2",
                second,
                "repaired",
                "repair",
                [
                    ("agent", "She", dict(status="UNRESOLVED_REFERENCE")),
                    ("patient", "pump"),
                ],
                resolution="UNRESOLVED",
            )
        ]
        clarified = [
            event(
                "journey-2",
                second,
                "repaired",
                "repair",
                [
                    ("agent", "She", dict(antecedent=("journey-2", second, "Mira"))),
                    ("patient", "pump"),
                ],
            )
        ]
        clarified[0]["message"] = "journey-3"
        rows = [
            dict(text=first, context="journey-shared", query={}, expected=initial),
            dict(
                text=second,
                context="journey-reference",
                query=dict(event_ids=[ambiguous[0]["event"]]),
                expected=ambiguous,
            ),
            dict(
                text=third,
                context="journey-reference",
                query=dict(event_ids=[ambiguous[0]["event"]]),
                expected=clarified,
            ),
        ]
    elif scenario == "journey-cursor":
        first = "The mechanic repaired the engine. The engine overheated."
        second = "Alice inspected the engine. She repaired the pump."
        initial = [
            event(
                "journey-1",
                first,
                "repaired",
                "repair",
                [("agent", "mechanic"), ("patient", "engine")],
            ),
            event(
                "journey-1",
                first,
                "overheated",
                "overheat",
                [("participant", "engine", dict(last=True))],
            ),
        ]
        final = [
            event(
                "journey-2",
                second,
                "inspected",
                "inspect",
                [("agent", "Alice"), ("patient", "engine")],
            ),
            event(
                "journey-2",
                second,
                "repaired",
                "repair",
                [
                    ("agent", "She", dict(antecedent=("journey-2", second, "Alice"))),
                    ("patient", "pump"),
                ],
            ),
        ]
        rows = [
            dict(text=first, context="journey-cursor", query={}, expected=initial),
            dict(
                text=second,
                context="journey-cursor",
                query={},
                expected=final,
                provenance=dict(withdraws_message_id="journey-1"),
            ),
        ]
    else:
        raise ValueError(scenario)
    for i, row in enumerate(rows):
        row["input"] = dict(
            message_id=f"journey-{i + 1}",
            content=row["text"],
            source_id="alice",
            timestamp=f"2026-12-15T00:00:{i + 1:02}Z",
            conversation_id=row["context"],
            provenance=row.get("provenance", {}),
        )
        row["query"] = dict(row["query"], conversation_id=row["context"])
        version = source_version(
            Message(
                row["input"]["message_id"],
                "fixture",
                "alice",
                row["input"]["timestamp"],
                row["text"],
                row["context"],
            )
        )
        for expected in row["expected"]:
            expected.update(
                context=row["context"],
                source_id="alice",
                source_version=version,
                profile_matches=True,
            )
    return rows


class JourneyConsumer:
    def __init__(self, root, scenario):
        self.root = root
        self.scenario = scenario
        self.stages = plan(scenario)
        self.phase = 0
        self.consumer = AnswerConsumer()
        self.issued = []
        self.seen = set()
        self.deliveries = []
        self.errors = []
        self.retries = 0
        self.core = 0
        self.first_query = False
        self.finished = False
        self.restart_requested = False
        self.did_restart = False
        self.transition = None
        self.pending = {}
        self.first_read = True
        self.stale_seen = False
        self.interrupted = False
        self.sent_final = False

    @property
    def query(self):
        return self.stages[self.phase]["query"]

    @property
    def expected(self):
        return self.stages[self.phase]["expected"]

    def receive(self, payload, elapsed):
        for item in payload.get("messages", []):
            call = item.get("tool_call_id")
            if item.get("role") != "tool" or call in self.seen:
                continue
            self.seen.add(call)
            scheduled = next((c for c in self.issued if c["id"] == call), None)
            if not scheduled or scheduled["action"] != "answers":
                continue
            text = str(item.get("content", ""))
            text = text[text.find("{") :]
            try:
                state = self.consumer.accept(text)
                if (
                    self.scenario == "journey-cursor"
                    and self.phase == 0
                    and state == "CONTINUE"
                ):
                    self.interrupted = True
                    self.transition = dict(self.query)
                    self.phase = 1
                    save(self.root / "input.json", self.stages[1]["input"])
                    self.pending = dict(cursor=self.consumer.next_cursor)
                    self.first_read = True
                    continue
                if state == "STALE_CURSOR":
                    self.retries += 1
                    self.stale_seen = True
                    if self.retries > 1:
                        raise ValueError("Journey retry bound exhausted")
                    self.consumer = AnswerConsumer()
                    self.pending = {}
                elif state == "CURRENT":
                    view = self.consumer.result()
                    self.pending = None
                    self.deliveries.append(
                        dict(
                            seconds=elapsed,
                            view=view,
                            phase=self.phase,
                            check=check(view, self.expected),
                            calls=self.consumer.calls,
                            characters=self.consumer.characters,
                        )
                    )
                    save(self.root / "consumer-current.json", view)
                    if self.scenario == "journey-cursor" and not self.did_restart:
                        self.restart_requested = True
                        self.did_restart = True
                        self.pending = dict(
                            cursor=self.consumer.verification_cursor, verify=True
                        )
                    elif self.phase + 1 < len(self.stages):
                        self.transition = dict(self.query)
                        self.phase += 1
                        save(self.root / "input.json", self.stages[self.phase]["input"])
                        self.consumer = AnswerConsumer()
                        self.pending = {}
                        self.first_read = True
                    else:
                        self.finished = True
                else:
                    self.pending = dict(
                        cursor=self.consumer.verification_cursor
                        if self.consumer.done
                        else self.consumer.next_cursor,
                        verify=self.consumer.done,
                    )
            except Exception as error:
                self.errors.append(repr(error))
                self.pending = None
                self.finished = True

    def next(self):
        if len(self.issued) >= 16:
            raise RuntimeError("Locked journey call allowance exhausted")
        wait = 0
        if self.transition is not None:
            action = "jobs"
            options = self.transition
            self.transition = None
        elif self.finished or len(self.issued) == 15:
            action = "send"
            options = {}
            self.sent_final = True
        else:
            action = "answers"
            options = dict(self.query, **(self.pending or {}))
            self.pending = None
            if self.first_read:
                wait = 15
                self.first_read = False
        call = dict(
            id="call-" + str(len(self.issued)),
            action=action,
            options=options,
            continuation="cursor" in options,
            phase=self.phase,
            wait_seconds=wait,
        )
        self.issued.append(call)
        if action == "send":
            value = dict(
                cycle16_final=True,
                status="INCOMPLETE",
                prefixes_completed=len(self.deliveries),
            )
            if self.consumer.current:
                value.update(
                    status="CURRENT_COMPLETE",
                    answers=semantic_answers(self.consumer.result()),
                )
            return call, "send", dict(channel="fixture", content=json.dumps(value))
        return call, "semantic_atoms", dict(action=action, payload=json.dumps(options))
