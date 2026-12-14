"""Explicit reconciliation of global contextual attention and role-local syntax."""

from __future__ import annotations
from .atomspace import identity
from .joint_grounding import JointPipeline
from .semantic_selection import select


class IntegratedPipeline(JointPipeline):
    def __init__(self, *args, profile, **kwargs):
        self.profile = profile
        self._role_view = None
        self.role_scorer = None
        self._role_frames = {}
        super().__init__(*args, **kwargs)
        if profile["effective"]["role_local"]["scorer"] != "frozen":
            from .role_evidence import RoleScorer

            self.role_scorer = RoleScorer.load(profile["paths"]["role"])
        self.composition = profile["effective"]["role_local"]["assignment"]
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
        if self.role_scorer is not None and work[3] == "compose":
            from .role_evidence import token_rows, candidates, features
            from .composition import event_frames

            key = identity(
                "role-frame-cache", message.content, self.role_scorer.contract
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
        return super().prepare_operation(message, work, budget)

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
        return super()._event_frames(doc)

    def role_candidates(self, rows, head, chosen):
        if self.role_scorer is None:
            return super().role_candidates(rows, head, chosen)
        from .registration_lattice import ENTITY

        return [r for r in rows if r["head"] == head and set(r["kinds"]) & ENTITY]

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
