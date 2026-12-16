"""Common non-oracle core readiness policy; every extra status call is charged."""

import json
from .cycle16_agent import CoreConsumer as Previous


class CoreConsumer(Previous):
    def __init__(self, root, scenario="ordinary"):
        super().__init__(root)
        self.scenario = scenario
        self.ready = False
        self.running_observed = False

    def receive(self, payload, elapsed):
        for item in payload.get("messages", []):
            call = item.get("tool_call_id")
            if item.get("role") != "tool" or call in self.seen:
                continue
            scheduled = next((c for c in self.issued if c["id"] == call), None)
            if not scheduled or scheduled["action"] not in {"refine", "jobs"}:
                continue
            raw = str(item.get("content", ""))
            try:
                value = json.loads(raw[raw.index("{") :]).get("result", {})
                jobs = {j["job_id"]: j["status"] for j in value.get("jobs", [])}
                self.running_observed |= jobs.get("main-1") == "running"
                target = "main-2" if self.scenario == "correction" else "main-1"
                self.ready = (
                    jobs.get(target) == "done"
                    and not any(
                        s in {"pending", "running", "failed"} for s in jobs.values()
                    )
                    and not value.get("pending_revisions")
                    and not value.get("jobs_omitted")
                )
            except (ValueError, TypeError):
                self.errors.append("Invalid required progress response")
        return super().receive(payload, elapsed)

    def next(self):
        if self.core >= 4 and not self.ready and self.pending is None:
            if len(self.issued) >= 16:
                raise RuntimeError("Locked sixteen-call readiness budget exhausted")
            options = dict(conversation_id="main-loop", wait_seconds=2.5)
            call = dict(
                id="call-" + str(len(self.issued)),
                action="jobs",
                options=options,
                continuation=False,
                readiness=True,
            )
            self.issued.append(call)
            return (
                call,
                "semantic_atoms",
                dict(action="jobs", payload=json.dumps(options)),
            )
        call, name, args = super().next()
        if call["action"] == "jobs":
            call["options"]["wait_seconds"] = 2.5
            args["payload"] = json.dumps(call["options"])
        return call, name, args
