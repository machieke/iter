"""Explicit reconciliation of global contextual attention and role-local syntax."""

from __future__ import annotations
from .atomspace import identity
from .joint_grounding import JointPipeline
from .semantic_selection import select


class IntegratedPipeline(JointPipeline):
    def __init__(self, *args, profile, **kwargs):
        self.profile = profile
        self.contracts16 = profile["effective"].get("contracts")
        self.contracts17 = (self.contracts16 or {}).get(
            "revision"
        ) == "contextual-revision-v17"
        self.contracts18 = (self.contracts16 or {}).get(
            "admission"
        ) == "coordinated-referents-v18"
        self.contracts19 = (self.contracts16 or {}).get(
            "reference"
        ) == "native-reference-v19"
        self._reference_guards = []
        self._role_view = None
        self.role_scorer = None
        self._role_frames = {}
        super().__init__(*args, **kwargs)
        if profile["effective"]["role_local"]["scorer"] != "frozen":
            from .role_evidence import RoleScorer
            from .role_decisions import RoleReadout

            cls = (
                RoleReadout
                if profile["effective"]["schema_version"] in {2, 3}
                else RoleScorer
            )
            self.role_scorer = cls.load(profile["paths"]["role"])
        self.composition = profile["effective"]["role_local"]["assignment"]
        if (
            profile["effective"]["schema_version"] in {2, 3}
            and profile["effective"]["role_local"]["decision"] == "alternatives"
        ):
            self.span_composition = "independent"
        if "relation_evidence" in profile["paths"]:
            from .relation_evidence import EvidencePredicate

            self.predicate_evidence = EvidencePredicate(
                profile["paths"]["relation_evidence"]
            )

    @property
    def operation_contract(self):
        return identity(
            "integrated-v14", self.profile["id"], super().operation_contract
        )

    def selection(self, message_id):
        if self._role_view is not None and self._role_view[0] == message_id:
            return self._role_view[1:]
        return super().selection(message_id)

    def _assertions(self, message, doc, refs, uncertain, speaker):
        marker, _ = super().selection(message.message_id)
        rows = self.rows(message.message_id)
        selected, scores, _, _ = select(
            doc, rows, method="syntax", budget=64, factor=0.25
        )
        chosen = set(selected)
        values = [
            [
                r["id"],
                "SELECTED" if r["id"] in chosen else "DEFERRED",
                float(s),
                "ROLE_LOCAL_SYNTAX",
            ]
            for r, s in zip(rows, scores)
        ]
        self._role_view = (message.message_id, marker, values)
        try:
            atoms, remove = super()._assertions(message, doc, refs, uncertain, speaker)
        finally:
            self._role_view = None
        atoms.append(
            [
                "Proposal",
                identity(
                    "role-local-view",
                    message.message_id,
                    self.version(message.message_id),
                    self.operation_contract,
                ),
                "ROLE_LOCAL_SELECTION",
                message.message_id,
                [self.profile["id"], values],
                "ATTENTION_NOT_SUPPORT",
            ]
        )
        return atoms, remove

    def prepare_operation(self, message, work, budget):
        self._reference_guards = []
        try:
            ticket = self._prepare_integrated_operation(message, work, budget)
            ticket["require"].extend(self._reference_guards)
        finally:
            self._reference_guards = []
        if self.contracts19:
            from .native_reference import projection_ticket

            ticket = projection_ticket(self, message, ticket)
        if self.contracts18:
            import json
            from .contextual_admission import inventory_arrival

            for atom in ticket["add"]:
                if atom[0] == "Proposal" and atom[2] == "CONTEXTUAL_BINDING_V17":
                    ticket["require"].extend(
                        ["Active", version]
                        for version in json.loads(atom[4])["dependencies"]
                    )
            ticket = inventory_arrival(self, message, ticket)
        return ticket

    def _prepare_integrated_operation(self, message, work, budget):
        if self.contracts17 and work[3] == "revise-context":
            from .contextual_revision import prepare

            return prepare(self, message, work, budget)
        if (
            self.profile["effective"]["schema_version"] in {2, 3}
            and self.role_scorer is not None
            and work[3] == "compose"
        ):
            return self._prepare_role15(message, work, budget)
        if self.role_scorer is not None and work[3] == "compose":
            from .role_evidence import token_rows, candidates, features
            from .composition import event_frames

            key = identity(
                "role-frame-cache",
                message.content,
                self.role_scorer.contract,
                *([self.profile["id"]] if self.contracts16 else []),
            )
            if key not in self._role_frames:
                doc = self.extractor.parse(message)
                frames, _ = event_frames(doc)
                rows = self.rows(message.message_id)
                pairs = [
                    (f["trigger"], h)
                    for f in frames
                    for h in candidates(doc, rows, f["trigger"])
                ]
                vectors = None
                if self.role_scorer.contextual:
                    vectors = self.encoder.encode(
                        message.content, token_rows(doc), budget
                    )[0]["mean-prefix"]
                predictions = self.role_scorer.predict(
                    features(doc, pairs, vectors, self.role_scorer.contextual)
                )
                decisions = {}
                for (trigger, head), (label, attachment, score) in zip(
                    pairs, predictions
                ):
                    decisions.setdefault(trigger, []).append(
                        (head, label, attachment, score)
                    )
                learned = []
                for frame in frames:
                    admitted = sorted(
                        (r for r in decisions.get(frame["trigger"], []) if r[2] > 0),
                        key=lambda r: (-r[2], r[0]),
                    )[:8]
                    learned.append(
                        dict(
                            frame,
                            roles=[
                                ("external:" + label, head)
                                for head, label, _, _ in admitted
                            ],
                        )
                    )
                self._role_frames[key] = (learned, decisions)
                while len(self._role_frames) > 8:
                    self._role_frames.pop(next(iter(self._role_frames)))
            self._current_role_key = key
            try:
                ticket = super().prepare_operation(message, work, budget)
                ticket["add"].append(
                    [
                        "Proposal",
                        identity("role-evidence", work, self.role_scorer.contract),
                        "ROLE_EVIDENCE",
                        message.message_id,
                        [
                            self.profile["id"],
                            self.role_scorer.contract,
                            [
                                [t, list(v)]
                                for t, values in sorted(
                                    self._role_frames[key][1].items()
                                )
                                for v in values
                            ],
                        ],
                        "UNCALIBRATED_INTERPRETATION_NOT_SUPPORT",
                    ]
                )
                return ticket
            finally:
                self._current_role_key = None
        ticket = super().prepare_operation(message, work, budget)
        if (
            self.contracts16
            and self.contracts16["contextual_references"]
            and work[3] == "compose"
        ):
            if self.contracts17:
                from .contextual_revision import clarification
            else:
                from .contextual_binding import clarification

            adds, removes, guards = clarification(self, message)
            ticket["add"].extend(adds)
            ticket["remove"].extend(removes)
            ticket["require"].extend(guards)
        return ticket

    def select_work(self, message, work, turn):
        if self.contracts17:
            recovery = [w for w in work if w[3] == "revise-context"]
            if recovery:
                return min(recovery, key=lambda w: (w[5], w[1]))
        return super().select_work(message, work, turn)

    def _prepare_role15(self, message, work, budget):
        from .role_decisions import candidates, features, assign
        from .role_evidence import token_rows
        from .composition import event_frames
        from .atomspace import canonical

        policy = self.profile["effective"]["role_local"]
        key = identity(
            "role-frame-cache-v15",
            message.message_id,
            self.version(message.message_id),
            message.content,
            self.profile["id"],
        )
        if key not in self._role_frames:
            doc = self.extractor.parse(message)
            frames, _ = event_frames(doc)
            rows = self.rows(message.message_id)
            pairs = [
                (f["trigger"], h)
                for f in frames
                for h in candidates(doc, rows, f["trigger"], policy["candidates"])
            ]
            vectors = self.encoder.encode(message.content, token_rows(doc), budget)[0][
                "mean-prefix"
            ]
            x = features(doc, pairs, vectors, self.role_scorer.width)
            scores = self.role_scorer.alternatives(x)
            historical = self.role_scorer.predict(x)
            decisions, by_trigger = {}, {}
            for (trigger, head), e, old in zip(pairs, scores, historical):
                by_trigger.setdefault(trigger, []).append((head, e, old))
            learned, records = [], []
            for frame in frames:
                trigger = frame["trigger"]
                values = by_trigger.get(trigger, [])
                heads = [v[0] for v in values]
                if policy["decision"] == "historical":
                    kept = sorted(
                        (v for v in values if v[2][1] > 0),
                        key=lambda v: (-v[2][1], v[0]),
                    )[:8]
                    roles = [("external:" + v[2][0], v[0]) for v in kept]
                    alternatives = []
                    receipt = dict(
                        solver="historical-positive-top8",
                        admitted_heads=len(heads),
                        output_heads=len(kept),
                    )
                else:
                    best, alternatives, receipt = assign(
                        doc,
                        trigger,
                        heads,
                        [v[1] for v in values],
                        policy["assignment"],
                    )
                    roles = [
                        ("external:" + label, h)
                        for h, c in zip(heads, best)
                        for label in c["roles"]
                    ]
                learned.append(dict(frame, roles=roles))
                decisions[trigger] = [
                    (h, old[0], old[1], old[2]) for h, _, old in values
                ]
                records.append(
                    dict(
                        trigger=trigger,
                        heads=heads,
                        occurrence_ids=[
                            [r["id"] for r in rows if r.get("head") == h] for h in heads
                        ],
                        evidence=[e for _, e, _ in values],
                        selected_roles=roles,
                        alternatives=alternatives,
                        receipt=receipt,
                    )
                )
            self._role_frames[key] = (learned, decisions, records)
            while len(self._role_frames) > 8:
                self._role_frames.pop(next(iter(self._role_frames)))
        self._current_role_key = key
        try:
            # Call the base composer directly: Cycle14's head filter must not rerun.
            ticket = JointPipeline.prepare_operation(self, message, work, budget)
            record = dict(
                contract="role-assignments-v15",
                profile=self.profile["id"],
                source_version=self.version(message.message_id),
                context=message.conversation_id,
                model=self.role_scorer.contract,
                frames=[
                    dict(
                        frame,
                        receipt={
                            k: v for k, v in frame["receipt"].items() if k != "seconds"
                        },
                    )
                    for frame in self._role_frames[key][2]
                ],
                evidence_kind="SOURCE_OCCURRENCES_AND_UNCALIBRATED_MODEL_SCORES",
            )
            publication_key = None
            payload = canonical(record)
            if self.profile["effective"]["schema_version"] == 3:
                from .role_decisions import pack_hypothesis

                publication_key = next(
                    r["head"]
                    for r in self.rows(message.message_id)
                    if r["id"] == work[1]
                )
                record["contract"] = "role-assignments-v15.1"
                record["frames"] = [
                    f for f in record["frames"] if f["trigger"] == publication_key
                ]
                payload = pack_hypothesis(record)
            ticket["add"].append(
                [
                    "Proposal",
                    identity(
                        "role-assignments-v15",
                        message.message_id,
                        self.version(message.message_id),
                        self.profile["id"],
                        *([publication_key] if publication_key is not None else []),
                    ),
                    "ROLE_ASSIGNMENTS_V15",
                    message.message_id,
                    payload,
                    "HYPOTHESES_NOT_SUPPORT",
                ]
            )
            ticket["detail"]["role_decision_seconds"] = sum(
                frame["receipt"].get("seconds", 0)
                for frame in self._role_frames[key][2]
            )
            return ticket
        finally:
            self._current_role_key = None

    def _event_frames(self, doc):
        key = getattr(self, "_current_role_key", None)
        if key is not None:
            frames = self._role_frames[key][0]
            return [
                f
                for f in frames
                if self._composition_trigger is None
                or f["trigger"] == self._composition_trigger
            ], {"learned_role_model": self.role_scorer.contract}
        if self.contracts16 and self.contracts16["shared_arguments"]:
            from .contextual_binding import frames_for_pipeline

            return frames_for_pipeline(self, doc)
        return super()._event_frames(doc)

    def role_candidates(self, rows, head, chosen):
        if self.role_scorer is None:
            return super().role_candidates(rows, head, chosen)
        from .registration_lattice import ENTITY

        broad = (
            self.profile["effective"].get("schema_version") in {2, 3}
            and self.profile["effective"]["role_local"]["candidates"] == "registered"
        )
        return [
            r for r in rows if r["head"] == head and (broad or set(r["kinds"]) & ENTITY)
        ]

    def role_unary(self, row, token, chosen, scores):
        key = getattr(self, "_current_role_key", None)
        if key is None:
            return super().role_unary(row, token, chosen, scores)
        values = self._role_frames[key][1].get(self._composition_trigger, [])
        evidence = next(
            (
                attachment + score
                for head, _, attachment, score in values
                if head == token.i
            ),
            0.0,
        )
        if (
            self.profile["effective"]["schema_version"] in {2, 3}
            and self.profile["effective"]["role_local"]["decision"] == "alternatives"
        ):
            # The role-level decision already chose attachment. Span binding must
            # preserve it even when the joint role score rescues a negative unary.
            evidence = 1.0
        return evidence + float(
            row["components"] == [[token.idx, token.idx + len(token.text)]]
        )

    def _ticket(self, *args, **kwargs):
        result = super()._ticket(*args, **kwargs)
        result["require"].append(["Active", self.profile["id"]])
        result["detail"]["profile_id"] = self.profile["id"]
        return result

    def register(self, message, budget):
        result = super().register(message, budget)
        result["profile_id"] = self.profile["id"]
        self.space.apply(
            identity(
                "source-profile",
                message.message_id,
                self.version(message.message_id),
                self.profile["id"],
            ),
            [
                [
                    "Proposal",
                    identity(
                        "source-profile",
                        message.message_id,
                        self.version(message.message_id),
                        self.profile["id"],
                    ),
                    "SOURCE_PROFILE",
                    message.message_id,
                    [self.version(message.message_id), self.profile["id"]],
                    "OPERATIONAL_NOT_SUPPORT",
                ]
            ],
            require=[["Active", self.profile["id"]]],
        )
        return result
