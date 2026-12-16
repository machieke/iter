"""Locked lifecycle plans composed from the authored development sequences."""

import copy
import json
from perception.answer_transport import AnswerConsumer
from .cycle17_fixtures import development
from .cycle17_check import check
from .cycle16_check import semantic_answers
from .cycle4_corpus import save


def plan(scenario):
    family = "dev-recovery" if scenario == "journey-recovery" else "dev-mixed-message"
    case = next(c for c in development() if c["name"] == family)
    rows = []
    for item in case["messages"]:
        row = dict(item, query=dict(case["query"], conversation_id=case["context"]))
        row["input"] = dict(
            message_id=item["id"],
            content=item["text"],
            source_id=item["source"],
            timestamp=item["timestamp"],
            conversation_id=item["context"],
            provenance=item["provenance"],
        )
        rows.append(row)
    if scenario == "journey-concurrent":
        # The withdrawal admits recovery and a long job. Correct that job when
        # its actual returned status is running; recovery still concerns c1.
        rows[-1]["input"]["content"] += " " + " ".join(
            f"Technician {i} inspected pump {i} beside engine {i}." for i in range(8)
        )
        rows[-1]["intermediate_only"] = True
        final = copy.deepcopy(rows[-1])
        final["intermediate_only"] = False
        final["input"].update(
            message_id=case["context"] + "-replacement",
            content="That update is withdrawn.",
            timestamp="2026-12-16T00:00:04Z",
            provenance=dict(withdraws_message_id=rows[-1]["input"]["message_id"]),
        )
        rows.append(final)
    if scenario == "journey-concurrent":
        # Forecast 4 + 4 + 5 page/verification calls, one stale check, one send.
        # Nine remaining calls cover observed progress; final scope includes both facts.
        for row in rows[1:3]:
            row["query"]["predicates"] = ["predicate:repair"]
            row["expected"] = [
                e for e in row["expected"] if e["predicate"] == "predicate:repair"
            ]
    rows[0]["setup_only"] = True
    return rows


class JourneyConsumer:
    def __init__(self, root, scenario):
        self.root, self.scenario = root, scenario
        self.stages = plan(scenario)
        self.phase = 1
        self.consumer = AnswerConsumer()
        self.issued, self.deliveries, self.errors = [], [], []
        self.seen = set()
        self.retries = self.core = 0
        self.first_query = self.finished = self.restart_requested = False
        self.did_restart = self.stale_seen = self.interrupted = self.sent_final = False
        self.ready = False
        self.pending = {}
        self.old_cursor = None
        self.old_scope = None
        self.running_observed = False
        self.transition = None

    @property
    def query(self):
        return self.stages[self.phase]["query"]

    @property
    def expected(self):
        return self.stages[self.phase]["expected"]

    @property
    def alternatives(self):
        return self.stages[self.phase]["alternatives"]

    def advance(self):
        self.phase += 1
        save(self.root / "input.json", self.stages[self.phase]["input"])
        self.ready = False
        self.consumer = AnswerConsumer()
        self.pending = {}

    def receive(self, payload, elapsed):
        for item in payload.get("messages", []):
            cid = item.get("tool_call_id")
            if item.get("role") != "tool" or cid in self.seen:
                continue
            self.seen.add(cid)
            scheduled = next((c for c in self.issued if c["id"] == cid), None)
            if not scheduled:
                continue
            raw = str(item.get("content", ""))
            try:
                raw = raw[raw.index("{") :]
                if scheduled["action"] == "jobs":
                    value = json.loads(raw).get("result", {})
                    jobs = {r["job_id"]: r["status"] for r in value.get("jobs", [])}
                    stage = self.stages[self.phase]
                    target = stage["input"]["message_id"]
                    if stage.get("intermediate_only") and jobs.get(target) == "running":
                        self.running_observed = True
                        self.advance()
                        continue
                    self.ready = (
                        jobs.get(target) == "done"
                        and not any(
                            s in {"pending", "running", "failed"} for s in jobs.values()
                        )
                        and not value.get("pending_revisions")
                        and not value.get("jobs_omitted")
                    )
                    continue
                if scheduled["action"] != "answers":
                    continue
                state = self.consumer.accept(raw)
                if state == "STALE_CURSOR":
                    self.retries += 1
                    self.stale_seen = True
                    if self.retries > 1:
                        raise ValueError("One stale restart exhausted")
                    self.consumer = AnswerConsumer()
                    self.pending = {}
                    self.old_cursor = None
                elif state == "CURRENT":
                    view = self.consumer.result()
                    self.deliveries.append(
                        dict(
                            seconds=elapsed,
                            view=view,
                            phase=self.phase,
                            check=check(view, self.expected, self.alternatives),
                            calls=self.consumer.calls,
                            characters=self.consumer.characters,
                        )
                    )
                    save(self.root / "consumer-current.json", view)
                    if self.phase + 1 < len(self.stages):
                        if self.scenario == "journey-concurrent" and self.phase == 2:
                            self.old_cursor = self.consumer.verification_cursor
                            self.old_scope = dict(self.query)
                            self.interrupted = True
                        self.advance()
                    elif self.scenario == "journey-recovery" and not self.did_restart:
                        self.restart_requested = self.did_restart = True
                        self.pending = dict(
                            cursor=self.consumer.verification_cursor, verify=True
                        )
                    else:
                        self.finished = True
                        self.pending = None
                else:
                    self.pending = dict(
                        cursor=self.consumer.verification_cursor
                        if self.consumer.done
                        else self.consumer.next_cursor,
                        verify=self.consumer.done,
                    )
            except Exception as error:
                self.errors.append(repr(error))
                self.finished = True
                self.pending = None

    def next(self):
        if len(self.issued) >= 24:
            raise RuntimeError("Locked 24-call journey allowance exhausted")
        if self.finished or len(self.issued) == 23:
            action, options = "send", {}
            self.sent_final = True
        elif not self.ready:
            action, options = (
                "jobs",
                dict(conversation_id=self.query["conversation_id"], wait_seconds=2.5),
            )
        else:
            action = "answers"
            if self.old_cursor and self.phase == len(self.stages) - 1:
                options = dict(self.old_scope, cursor=self.old_cursor, verify=True)
            else:
                options = dict(self.query, **(self.pending or {}))
        call = dict(
            id="call-" + str(len(self.issued)),
            action=action,
            options=options,
            continuation="cursor" in options,
            phase=self.phase,
        )
        self.issued.append(call)
        if action == "send":
            value = dict(
                cycle16_final=True,
                status="CURRENT_COMPLETE"
                if self.finished and not self.errors and self.consumer.current
                else "INCOMPLETE",
                prefixes_completed=len(self.deliveries),
            )
            if self.consumer.current:
                value["answers"] = semantic_answers(self.consumer.result())
            return call, "send", dict(channel="fixture", content=json.dumps(value))
        return call, "semantic_atoms", dict(action=action, payload=json.dumps(options))
