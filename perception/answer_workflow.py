"""Reusable finite-budget workflows driven exclusively by delivered responses.

Obligations, ingress callbacks and scopes come from the caller. No expected
answers, fixture names, candidate counts or native readback enter this module.
Unknown future page sizes remain unknown; a reservation never implies readiness.
"""

import json
import os
from .answer_transport import AnswerConsumer


def response_json(text):
    text = str(text)
    return text[text.index("{") :]


class Delivery:
    def __init__(self, scope, target, stale_allowance=1):
        self.scope, self.target = dict(scope), target
        self.reader = AnswerConsumer()
        self.ready = False
        self.jobs = {}
        self.retries = 0
        self.stale_allowance = stale_allowance
        self.last_readiness = None
        self.pending = None
        self.failure = None
        self.expected_admission = None

    def progress(self, text):
        value = json.loads(response_json(text)).get("result", {})
        self.jobs = {j["job_id"]: j["status"] for j in value.get("jobs", [])}
        r = value.get("readiness", {})
        self.last_readiness = r
        admission = value.get("admission", {})
        self.failure = (
            "Admission acknowledgement mismatch"
            if admission.get("status") == "ADMISSION_MISMATCH"
            else "Missing or incompatible readiness receipt"
            if r.get("contract") != "semantic-readiness-v18"
            else r.get("status")
            if r.get("status") in {"FAILED", "UNAVAILABLE_PROFILE"}
            else None
        )
        admission_ok = True
        if os.getenv("ITER_RUNTIME_V19") == "1" and self.target is not None:
            admission_ok = bool(
                admission.get("contract") == "channel-admission-v19"
                and admission.get("admitted")
                and admission.get("message") == self.target
            )
            if self.expected_admission is not None:
                admission_ok = (
                    admission_ok
                    and admission.get("fingerprint") == self.expected_admission
                )
            target = next(
                (j for j in value.get("jobs", []) if j["job_id"] == self.target), {}
            )
            if target.get("status") == "done":
                admission_ok = admission_ok and target.get(
                    "source_version"
                ) == admission.get("source_version")
            if admission.get("admitted") and not admission_ok:
                self.failure = "Admission acknowledgement mismatch"
        self.ready = bool(
            admission_ok
            and r.get("contract") == "semantic-readiness-v18"
            and r.get("ready")
            and self.jobs.get(self.target) == "done"
            and not value.get("jobs_omitted")
            and not value.get("pending_revisions")
        )
        return self.ready

    def accept(self, text):
        raw = response_json(text)
        state = self.reader.accept(raw)
        if state == "STALE_CURSOR":
            self.retries += 1
            if self.retries > self.stale_allowance:
                raise ValueError("Bounded stale-cursor allowance exhausted")
            self.reader = AnswerConsumer()
            self.pending = {}
        elif state == "CURRENT":
            receipt = json.loads(raw)
            self.reader.semantic_complete = bool(
                receipt.get("semantic_complete") is True
                and str(receipt.get("readiness_revision", "")).startswith(
                    "semantic-readiness-v18:"
                )
                and (self.target is None or self.jobs.get(self.target) == "done")
            )
            self.ready = self.reader.semantic_complete
            self.pending = (
                None
                if self.ready
                else dict(cursor=self.reader.verification_cursor, verify=True)
            )
            return self.reader.result() if self.ready else None
        else:
            self.pending = dict(
                cursor=self.reader.verification_cursor
                if self.reader.done
                else self.reader.next_cursor,
                verify=self.reader.done,
            )
        return None

    def answer_options(self):
        return dict(self.scope, page_cost=True, **(self.pending or {}))

    def reservation(self, calls_left, mandatory_left, stale_applicable=False):
        pages = 0 if self.reader.done else self.reader.pages_remaining
        known = pages is not None
        verification = int(not self.reader.current or not self.reader.semantic_complete)
        # 64 is the declared protocol scan bound, not a payload-size guess.
        upper = pages + verification if known else 64 + 1
        return dict(
            calls_left=calls_left,
            mandatory_left=mandatory_left,
            remaining_pages=pages,
            page_cost_known=known,
            page_cost_upper=upper,
            verification=verification,
            stale_restart_applicable=bool(stale_applicable),
            restart_page_cost="UNKNOWN" if stale_applicable else 0,
            minimum_remaining=mandatory_left + (pages + verification if known else 0),
            final_send_reserved=True,
            provably_fits=known
            and not stale_applicable
            and mandatory_left + upper <= calls_left,
        )

    def terminal(self, complete, mandatory_left=0):
        good = bool(
            complete
            and not mandatory_left
            and self.ready
            and self.reader.current
            and self.reader.semantic_complete
        )
        value = dict(
            status="CURRENT_COMPLETE" if good else "INCOMPLETE",
            mandatory_remaining=mandatory_left,
        )
        if self.reader.done:
            value["answer"] = dict(
                scope=self.scope,
                snapshot=self.reader.snapshot,
                historical=not good,
                verified_current=self.reader.current,
                semantic_complete=self.reader.semantic_complete,
                document=self.reader.result(require_current=False),
            )
        value["resume"] = dict(
            scope=self.scope,
            target=self.target,
            snapshot=self.reader.snapshot,
            cursor=self.reader.verification_cursor
            if self.reader.done
            else self.reader.next_cursor,
            verify=self.reader.done,
            profile=(
                value.get("answer", {})
                .get("document", {})
                .get("manifest", {})
                .get("profile")
            ),
            revalidation_required=True,
        )
        return value


class Workflow:
    """One query scope plus caller-declared mandatory actions, with continuations."""

    def __init__(
        self,
        actions,
        scope,
        target,
        *,
        call_cap=16,
        on_delivery=lambda d: None,
        time_budget=240,
        running_target=None,
        channel="response",
    ):
        self.channel = channel
        self.actions = [dict(a) for a in actions]
        self.scope = dict(scope)
        self.delivery = Delivery(scope, target)
        self.call_cap, self.time_budget = call_cap, time_budget
        self.on_delivery, self.running_target = on_delivery, running_target
        self.core = 0
        self.issued, self.deliveries, self.errors, self.decisions = [], [], [], []
        self.seen = set()
        self.first_query = True
        self.running_observed = False
        self.elapsed = 0.0
        self.terminal_sent = False

    @property
    def consumer(self):
        return self.delivery.reader

    @property
    def retries(self):
        return self.delivery.retries

    @property
    def pending(self):
        return self.delivery.pending

    def receive(self, payload, elapsed):
        self.elapsed = elapsed
        for item in payload.get("messages", []):
            cid = item.get("tool_call_id")
            if item.get("role") != "tool" or cid in self.seen:
                continue
            self.seen.add(cid)
            scheduled = next((c for c in self.issued if c["id"] == cid), None)
            if not scheduled:
                continue
            try:
                if scheduled["action"] in {"jobs", "refine"}:
                    self.delivery.progress(item["content"])
                    if self.delivery.failure:
                        self.errors.append(self.delivery.failure)
                    self.running_observed |= bool(
                        self.running_target
                        and self.delivery.jobs.get(self.running_target) == "running"
                    )
                elif scheduled["action"] == "answers":
                    view = self.delivery.accept(item["content"])
                    if view is not None:
                        d = dict(
                            seconds=elapsed,
                            view=view,
                            calls=self.consumer.calls,
                            characters=self.consumer.characters,
                            query=scheduled["options"],
                        )
                        self.deliveries.append(d)
                        self.on_delivery(d)
            except Exception as error:
                self.errors.append(repr(error))

    def issue(
        self, action, options, *, continuation=False, readiness=False, final=False
    ):
        call = dict(
            id="call-" + str(len(self.issued)),
            action=action,
            options=options,
            continuation=continuation,
            readiness=readiness,
        )
        if os.getenv("ITER_RUNTIME_V19") == "1" and action in {"jobs", "refine"}:
            options["admission_channel"] = self.channel
        self.issued.append(call)
        if action == "send":
            value = self.delivery.terminal(
                not self.errors, len(self.actions) - self.core if final else 0
            )
            value["final"] = final
            value["workflow_remaining"] = len(self.actions) - self.core
            value["workflow_complete"] = final and value["status"] == "CURRENT_COMPLETE"
            self.terminal_sent |= final
            return call, "send", dict(content=json.dumps(value), channel=self.channel)
        return call, "semantic_atoms", dict(action=action, payload=json.dumps(options))

    def next(self):
        remaining = self.call_cap - len(self.issued)
        if remaining <= 0 or self.terminal_sent:
            raise RuntimeError("Workflow exhausted")
        decision = self.delivery.reservation(
            remaining,
            len(self.actions) - self.core,
            self.retries < self.delivery.stale_allowance
            and bool(self.consumer.snapshot),
        )
        decision.update(
            seconds_left=max(0.0, self.time_budget - self.elapsed), core=self.core
        )
        self.decisions.append(decision)
        if (
            self.errors
            or self.elapsed >= self.time_budget - 5.0
            or (
                decision["page_cost_known"]
                and decision["minimum_remaining"] > remaining
            )
            or (remaining == 1 and self.core != len(self.actions) - 1)
        ):
            return self.issue("send", {}, final=True)
        if self.delivery.pending is not None and self.delivery.ready:
            return self.issue(
                "answers", self.delivery.answer_options(), continuation=True
            )
        obligation = self.actions[self.core]
        if obligation["action"] == "answers" and not self.delivery.ready:
            wait = min(3.0, max(0.0, self.time_budget - self.elapsed - 1.0))
            return self.issue(
                "jobs",
                dict(
                    self.scope, required_message=self.delivery.target, wait_seconds=wait
                ),
                readiness=True,
            )
        self.core += 1
        action, options = (
            obligation["action"],
            dict(self.scope, **obligation.get("options", {})),
        )
        if obligation.get("target"):
            self.delivery.target = obligation["target"]
            self.delivery.ready = False
        if action in {"jobs", "refine"}:
            options["required_message"] = self.delivery.target
            options["wait_seconds"] = (
                min(3.0, max(0.0, self.time_budget - self.elapsed - 1.0))
                if obligation.get("wait")
                else 0
            )
            if obligation.get("observe_running"):
                options["observe_running"] = obligation["observe_running"]
        elif action == "answers":
            if self.consumer.current:
                self.delivery.pending = dict(
                    cursor=self.consumer.verification_cursor, verify=True
                )
            options = self.delivery.answer_options()
        elif action == "pln":
            events = []
            if self.consumer.current:
                view = self.consumer.result()
                events = [
                    view["records"][a]["value"]["event"]
                    for a in view["manifest"]["answers"]
                    if view["records"][a]["value"]["predicate"]
                    == obligation.get("predicate")
                ]
            options = dict(
                self.scope, event_id=events[0] if events else "NO_CURRENT_EVENT"
            )
        return self.issue(
            action, options, final=action == "send" and self.core == len(self.actions)
        )


class Lifecycle:
    """Caller-supplied ingress/prefix schedule using the same Delivery engine."""

    def __init__(
        self,
        stages,
        *,
        call_cap=24,
        time_budget=240,
        restart=False,
        channel="response",
        reject_stale=False,
        on_ingress=lambda i: None,
        on_delivery=lambda d: None,
    ):
        if any(
            set(s) - {"input", "query", "setup_only", "intermediate_only"}
            for s in stages
        ):
            raise ValueError("Workflow schedule cannot contain evaluation labels")
        self.channel = channel
        self.stages = stages
        self.phase = 1 if stages[0].get("setup_only") else 0
        self.call_cap, self.time_budget = call_cap, time_budget
        self.on_ingress, self.on_delivery = on_ingress, on_delivery
        self.restart, self.reject_stale = restart, reject_stale
        self.delivery = Delivery(self.query, stages[self.phase]["input"]["message_id"])
        if os.getenv("ITER_RUNTIME_V19") == "1":
            from .admission import expected

            self.delivery.expected_admission = expected(
                stages[self.phase]["input"], self.channel
            )
        self.issued, self.deliveries, self.errors, self.decisions = [], [], [], []
        self.seen = set()
        self.first_query = self.finished = self.restart_requested = self.did_restart = (
            False
        )
        self.stale_seen = self.interrupted = self.sent_final = self.running_observed = (
            False
        )
        self.old_cursor = self.old_scope = None
        self.core = 0
        self.elapsed = 0.0
        self.total_retries = 0

    @property
    def query(self):
        return self.stages[self.phase]["query"]

    @property
    def consumer(self):
        return self.delivery.reader

    @property
    def retries(self):
        return self.total_retries + self.delivery.retries

    def advance(self):
        self.total_retries += self.delivery.retries
        self.phase += 1
        self.on_ingress(self.stages[self.phase]["input"])
        self.delivery = Delivery(
            self.query,
            self.stages[self.phase]["input"]["message_id"],
            max(0, 1 - self.total_retries),
        )

        if os.getenv("ITER_RUNTIME_V19") == "1":
            from .admission import expected

            self.delivery.expected_admission = expected(
                self.stages[self.phase]["input"], self.channel
            )

    def receive(self, payload, elapsed):
        self.elapsed = elapsed
        for item in payload.get("messages", []):
            cid = item.get("tool_call_id")
            if item.get("role") != "tool" or cid in self.seen:
                continue
            self.seen.add(cid)
            scheduled = next((c for c in self.issued if c["id"] == cid), None)
            if not scheduled:
                continue
            try:
                if scheduled["action"] == "jobs":
                    self.delivery.progress(item["content"])
                    if self.delivery.failure:
                        self.errors.append(self.delivery.failure)
                    if (
                        self.stages[self.phase].get("intermediate_only")
                        and self.delivery.jobs.get(self.delivery.target) == "running"
                    ):
                        self.running_observed = True
                        self.advance()
                elif scheduled["action"] == "answers":
                    old_retries = self.delivery.retries
                    view = self.delivery.accept(item["content"])
                    if self.delivery.retries != old_retries:
                        self.stale_seen = True
                        self.old_cursor = None
                    if view is None:
                        continue
                    d = dict(
                        seconds=elapsed,
                        view=view,
                        phase=self.phase,
                        calls=self.consumer.calls,
                        characters=self.consumer.characters,
                    )
                    self.deliveries.append(d)
                    self.on_delivery(d)
                    if self.phase + 1 < len(self.stages):
                        if self.reject_stale and self.stages[self.phase + 1].get(
                            "intermediate_only"
                        ):
                            self.old_cursor, self.old_scope = (
                                self.consumer.verification_cursor,
                                dict(self.query),
                            )
                            self.interrupted = True
                        self.advance()
                    elif self.restart and not self.did_restart:
                        self.restart_requested = self.did_restart = True
                        self.delivery.pending = dict(
                            cursor=self.consumer.verification_cursor, verify=True
                        )
                    else:
                        self.finished = True
            except Exception as error:
                self.errors.append(repr(error))
                self.finished = False

    def next(self):
        left = self.call_cap - len(self.issued)
        if left <= 0 or self.sent_final:
            raise RuntimeError("Lifecycle exhausted")
        future = (
            sum(
                1 if s.get("intermediate_only") else 3
                for s in self.stages[self.phase + 1 :]
            )
            + 1
        )
        decision = self.delivery.reservation(left, future, bool(self.old_cursor))
        decision.update(
            phase=self.phase,
            seconds_left=max(0.0, self.time_budget - self.elapsed),
            future_page_cost="UNKNOWN" if self.phase + 1 < len(self.stages) else "NONE",
        )
        self.decisions.append(decision)
        if (
            self.finished
            or self.errors
            or left == 1
            or self.elapsed >= self.time_budget - 5.0
            or (decision["page_cost_known"] and decision["minimum_remaining"] > left)
        ):
            action, options = "send", {}
            self.sent_final = True
        elif not self.delivery.ready:
            action, options = (
                "jobs",
                dict(
                    conversation_id=self.query["conversation_id"],
                    required_message=self.delivery.target,
                    wait_seconds=min(
                        3.0, max(0.0, self.time_budget - self.elapsed - 1.0)
                    ),
                ),
            )
            if self.stages[self.phase].get("intermediate_only"):
                options["observe_running"] = self.delivery.target
        else:
            action = "answers"
            options = (
                dict(
                    self.old_scope, cursor=self.old_cursor, verify=True, page_cost=True
                )
                if self.old_cursor and self.phase == len(self.stages) - 1
                else self.delivery.answer_options()
            )
        if os.getenv("ITER_RUNTIME_V19") == "1" and action == "jobs":
            from .admission import expected

            options["admission_channel"] = self.channel
            options["expected_admission"] = expected(
                self.stages[self.phase]["input"], self.channel
            )
        call = dict(
            id="call-" + str(len(self.issued)),
            action=action,
            options=options,
            continuation="cursor" in options,
            phase=self.phase,
        )
        self.issued.append(call)
        if action == "send":
            value = self.delivery.terminal(
                self.finished and not self.errors, 0 if self.finished else 1
            )
            value.update(final=True, prefixes_completed=len(self.deliveries))
            return call, "send", dict(channel=self.channel, content=json.dumps(value))
        return call, "semantic_atoms", dict(action=action, payload=json.dumps(options))
