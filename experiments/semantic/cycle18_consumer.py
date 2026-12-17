"""Evaluation adapters supply schedules; production controllers never receive gold."""

import json
from perception.answer_workflow import Workflow, Lifecycle
from .cycle17_journeys import plan
from .cycle17_check import check
from .cycle4_corpus import save


class Adapter:
    def __getattr__(self, name):
        return getattr(self.engine, name)

    def __setattr__(self, name, value):
        if name in {"engine", "root", "gold", "audit"} or "engine" not in self.__dict__:
            object.__setattr__(self, name, value)
        else:
            setattr(self.engine, name, value)

    def receive(self, payload, elapsed):
        self.engine.receive(payload, elapsed)

    def next(self):
        result = self.engine.next()
        save(self.root / "budget-decisions.json", self.engine.decisions)
        call, name, args = result
        if name == "send":
            value = json.loads(args["content"])
            value["cycle16_final"] = value["final"]
            args["content"] = json.dumps(value)
        return call, name, args


class CoreConsumer(Adapter):
    def __init__(self, root, scenario):
        self.root = root
        target = "main-2" if scenario == "correction" else "main-1"
        actions = [
            dict(action="refine"),
            dict(action="jobs", wait=True),
            dict(action="selected", options=dict(message_id="main-1")),
            dict(action="refine", target=target, wait=True),
            dict(action="answers"),
            dict(action="pln", predicate="predicate:overheat"),
            dict(action="answers"),
            dict(action="send"),
            dict(action="jobs", wait=True),
            dict(action="send"),
        ]
        if scenario == "correction":
            actions[1]["observe_running"] = "main-1"
        self.engine = Workflow(
            actions,
            dict(conversation_id="main-loop"),
            "main-1",
            channel="fixture",
            running_target="main-1" if scenario == "correction" else None,
            on_delivery=lambda d: save(root / "consumer-current.json", d["view"]),
        )


class JourneyConsumer(Adapter):
    def __init__(self, root, scenario):
        self.root = root
        self.gold = plan(scenario)
        self.audit = []
        stages = [
            {
                k: v
                for k, v in s.items()
                if k in {"input", "query", "setup_only", "intermediate_only"}
            }
            for s in self.gold
        ]

        def delivered(d):
            # This callback annotates emitted evidence only. The controller does
            # not inspect its return value or the added check.
            stage = self.gold[d["phase"]]
            recorded = dict(
                d, check=check(d["view"], stage["expected"], stage["alternatives"])
            )
            self.audit.append(recorded)
            save(root / "consumer-current.json", d["view"])

        self.engine = Lifecycle(
            stages,
            channel="fixture",
            restart=scenario == "journey-recovery",
            reject_stale=scenario == "journey-concurrent",
            on_ingress=lambda i: save(root / "input.json", i),
            on_delivery=delivered,
        )

    @property
    def expected(self):
        return self.gold[self.phase]["expected"]

    @property
    def alternatives(self):
        return self.gold[self.phase]["alternatives"]

    @property
    def deliveries(self):
        return self.audit
