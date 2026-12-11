"""Native occurrence registration and guarded, resumable interpretation operations."""

from __future__ import annotations

import time

from .atom_lattice import occurrence_atoms
from .atom_pipeline import SELF, seed_atoms
from .atomspace import canonical, identity, variable as V
from .composition import CompositionalPipeline, event_frames
from .registration_lattice import CONTRACT, ENTITY, RegistrationLattice, source_version

OPS = ("represent", "candidates", "identity", "compose", "relations", "infer")
STATES = {
    "represent": "REGISTERED",
    "candidates": "REPRESENTED",
    "identity": "CANDIDATES",
    "compose": "REFINED",
    "relations": "REFINED",
    "infer": "REFINED",
    "done": "REFINED",
}


class LazyPipeline(CompositionalPipeline):
    def __init__(
        self,
        space,
        extractor=None,
        *,
        selection="high-recall",
        span_budget=256,
        antecedent_limit=32,
        identity_policy="deferred",
        policy="fifo",
        relation_policy="union",
        top_k=8,
        **kwargs,
    ):
        if identity_policy not in {
            "none",
            "lexical",
            "contextual",
            "learned",
            "graph",
            "fused",
            "immediate",
            "strict",
            "deferred",
        }:
            raise ValueError("Unknown lazy identity policy")
        if antecedent_limit not in {16, 32, 64, 128} or not 1 <= top_k <= 8:
            raise ValueError("Unadmitted antecedent bounds")
        super().__init__(
            space,
            extractor or RegistrationLattice(selection, span_budget),
            identity_policy="none",
            **kwargs,
        )
        self.binding_policy, self.antecedent_limit = identity_policy, antecedent_limit
        self.policy, self.relation_policy, self.top_k = policy, relation_policy, top_k
        self.vectors, self.learned_links = {}, {}
        self._composition_trigger = None

    def _query(self, pattern, template=None, limit=100000):
        return self.space.query(pattern, template, limit)

    def version(self, message_id):
        found = self._query(
            [
                ",",
                [
                    "Proposal",
                    V("v"),
                    "EVIDENCE_VERSION",
                    message_id,
                    V("p"),
                    "ACTIVE_INPUT",
                ],
                ["Active", V("v")],
            ],
            V("v"),
        )
        if len(found) != 1:
            raise ValueError("Expected exactly one active evidence version")
        return found[0]

    def context_version(self, context):
        found = self._query(
            [
                ",",
                [
                    "Proposal",
                    V("v"),
                    "CONTEXT_VERSION",
                    context,
                    V("p"),
                    "ACTIVE_INPUT",
                ],
                ["Active", V("v")],
            ],
            V("v"),
        )
        if len(found) > 1:
            raise ValueError("Multiple active context versions")
        return found[0] if found else None

    def work(self, message_id):
        return self._query(
            [
                ",",
                ["Occurrence", V("o"), message_id, V("s"), V("t"), V("x")],
                ["Work", V("o"), V("v"), V("op"), V("c"), V("rank")],
            ],
            ["Work", V("o"), V("v"), V("op"), V("c"), V("rank")],
        )

    def rows(self, message_id):
        occurrences = self._query(
            ["Occurrence", V("o"), message_id, V("s"), V("t"), V("x")]
        )
        metadata = self._query(
            [
                ",",
                ["Occurrence", V("o"), message_id, V("s"), V("t"), V("x")],
                ["Proposal", V("p"), "REGISTRATION", V("o"), V("meta"), "SOURCE_ONLY"],
            ],
            [V("o"), V("meta")],
        )
        meta = dict(metadata)
        return [
            dict(
                id=a[1],
                message=a[2],
                components=a[3],
                surface=a[4],
                head=meta[a[1]][0] if meta[a[1]][0] >= 0 else None,
                head_offset=meta[a[1]][1],
                kinds=meta[a[1]][2],
                lexical=meta[a[1]][3],
                pos=meta[a[1]][4],
                entity_type=meta[a[1]][5],
                number=meta[a[1]][6],
                sentence=meta[a[1]][7],
            )
            for a in occurrences
            if a[1] in meta
        ]

    def register(self, message, budget):
        budget.check()
        old = self._query(
            ["Message", message.message_id, V("c"), V("s"), V("t"), V("x"), V("q")]
        )
        if old and old[0][1:6] != [
            message.message_id,
            message.conversation_id,
            message.source_id,
            message.timestamp,
            message.content,
        ]:
            raise ValueError(
                "Message identity is immutable; changed text requires new source revision"
            )
        if old and not self._query(
            ["Proposal", V("p"), "ATOM_CONTRACT", message.message_id, CONTRACT, V("s")]
        ):
            raise ValueError("Incompatible old stages; fresh isolated ingest required")
        doc, rows, _, detail = self.extractor.extract(message)
        source = source_version(message)
        if not old:
            prior_context = self.context_version(message.conversation_id)
            context_version = identity(
                "context-version", message.conversation_id, source, prior_context
            )
            count = len(
                self._query(
                    ["Message", V("m"), V("c"), V("s"), V("t"), V("x"), V("q")], V("m")
                )
            )
            self.space.apply(
                identity("register-source", source),
                [
                    [
                        "Message",
                        message.message_id,
                        message.conversation_id,
                        message.source_id,
                        message.timestamp,
                        message.content,
                        count,
                    ],
                    [
                        "Proposal",
                        identity("contract", source),
                        "ATOM_CONTRACT",
                        message.message_id,
                        CONTRACT,
                        "OPT_IN",
                    ],
                    [
                        "Proposal",
                        source,
                        "EVIDENCE_VERSION",
                        message.message_id,
                        source,
                        "ACTIVE_INPUT",
                    ],
                    ["Active", source],
                    [
                        "Proposal",
                        context_version,
                        "CONTEXT_VERSION",
                        message.conversation_id,
                        source,
                        "ACTIVE_INPUT",
                    ],
                    ["Active", context_version],
                    *seed_atoms(),
                ],
                remove=[["Active", prior_context]] if prior_context else [],
                require=[["Active", prior_context]] if prior_context else [],
                absent=[]
                if prior_context
                else [
                    [
                        ",",
                        [
                            "Proposal",
                            V("cv"),
                            "CONTEXT_VERSION",
                            message.conversation_id,
                            V("p"),
                            "ACTIVE_INPUT",
                        ],
                        ["Active", V("cv")],
                    ]
                ],
            )
        version = self.version(message.message_id)
        # A committed batch receipt makes cancellation between batches replay-safe.
        added = 0
        for start in range(0, len(rows), 64):
            budget.check()
            batch_id = identity("register-batch", source, start)
            if self._query(["Delta", batch_id, V("hash")]):
                continue
            atoms = []
            for rank, row in enumerate(rows[start : start + 64], start):
                t = doc[row["head"]] if row["head"] is not None else None
                meta = [
                    row["head"] if t is not None else -1,
                    row.get("head_offset", row["components"][0][0]),
                    row["kinds"],
                    row["surface"].casefold(),
                    t.pos_ if t is not None else "UNKNOWN",
                    t.ent_type_ or "UNKNOWN" if t is not None else "UNKNOWN",
                    "Plural"
                    if t is not None and "Plur" in t.morph.get("Number")
                    else "Sing",
                    t.sent.start if t is not None else -1,
                ]
                atoms += occurrence_atoms(row, CONTRACT)
                atoms += [
                    [
                        "Evidence",
                        identity("registration-evidence", row["id"]),
                        message.message_id,
                        row["id"],
                    ],
                    [
                        "Proposal",
                        identity("registered", row["id"]),
                        "REGISTRATION",
                        row["id"],
                        meta,
                        "SOURCE_ONLY",
                    ],
                    [
                        "Refinement",
                        identity("registered-state", row["id"], source),
                        row["id"],
                        source,
                        "register",
                        "REGISTERED",
                        ["SOURCE_ONLY", row["kinds"]],
                    ],
                    [
                        "Work",
                        row["id"],
                        version,
                        "represent",
                        self.operation_contract,
                        rank,
                    ],
                ]
            receipt = self.space.apply(
                batch_id,
                atoms,
                require=[["Active", version]],
            )
            added += 0 if receipt.get("replayed") else len(rows[start : start + 64])
        return dict(
            detail,
            newly_registered=added,
            registered=len(self.rows(message.message_id)),
            version=version,
            semantic_claims_from_registration=0,
        )

    @property
    def operation_contract(self):
        encoder = (
            self.encoder.contracts["mean-prefix"].identity
            if self.encoder is not None
            else "symbolic-source-v1"
        )
        return identity(
            "refinement-contract",
            CONTRACT,
            encoder,
            self.binding_policy,
            self.antecedent_limit,
            self.top_k,
            self.relation_policy,
        )

    def state(self, message_id, limit=64):
        version = self.version(message_id)
        work = {w[1]: w for w in self.work(message_id) if w[2] == version}
        rows = self.rows(message_id)
        return [
            dict(
                occurrence=r["id"],
                spans=r["components"],
                kinds=r["kinds"],
                state=STATES[work[r["id"]][3]] if r["id"] in work else "REFINED",
                pending=work[r["id"]][3] if r["id"] in work else None,
                evidence_version=version,
            )
            for r in rows[:limit]
        ]

    def invalidate(self, message_id, evidence_id, *, reenter=True):
        old = self.version(message_id)
        version = identity(
            "evidence-version",
            source_version_from_native(self, message_id),
            evidence_id,
        )
        if version == old:
            return version
        rows = self.rows(message_id)
        remove = [["Active", old], *self.work(message_id)]
        support = self._query(
            ["Support", V("e"), V("a"), message_id, V("c"), V("k")], V("e")
        )
        remove += [["Active", e] for e in support]
        for evidence in support:
            remove += self.dependent_removals(evidence)
        add = [
            [
                "Proposal",
                version,
                "EVIDENCE_VERSION",
                message_id,
                evidence_id,
                "ACTIVE_INPUT",
            ],
            ["Active", version],
        ]
        for rank, r in enumerate(rows):
            add.append(
                [
                    "Refinement",
                    identity("invalidate", r["id"], version),
                    r["id"],
                    version,
                    "invalidate",
                    "INVALIDATED",
                    old,
                ]
            )
            if reenter:
                add.append(
                    [
                        "Work",
                        r["id"],
                        version,
                        "represent",
                        self.operation_contract,
                        rank,
                    ]
                )
        # 1024 rows plus work/history fits the existing 5000-atom transaction cap.
        self.space.apply(
            identity("invalidate-source", message_id, evidence_id),
            add,
            remove,
            require=[["Active", old]],
        )
        return version

    def candidates(self, message, row):
        messages = self._query(
            [
                "Message",
                V("m"),
                message.conversation_id,
                message.source_id,
                V("t"),
                V("x"),
                V("q"),
            ]
        )
        prior = []
        for m in sorted(messages, key=lambda a: (a[4], a[6], a[1])):
            if m[4] > message.timestamp:
                continue
            for other in self.rows(m[1]):
                if not set(other["kinds"]) & ENTITY:
                    continue
                if (
                    m[1] == message.message_id
                    and other["components"][0][0] >= row["components"][0][0]
                ):
                    continue
                prior.append(other)
        bounded = prior[-self.antecedent_limit :]
        # Retrieval-assisted lexical matches beyond recency: within the same total bound.
        long = [
            r for r in prior[: -self.antecedent_limit] if r["lexical"] == row["lexical"]
        ][-8:]
        candidates = (
            (long + bounded)[-self.antecedent_limit :]
            if not long
            else long + bounded[: self.antecedent_limit - len(long)]
        )
        scored = []
        import numpy as np

        for r in candidates:
            lexical = float(r["lexical"] == row["lexical"])
            compatible = float(
                r["number"] == row["number"]
                and (
                    row["entity_type"] == "UNKNOWN"
                    or r["entity_type"] in {"UNKNOWN", row["entity_type"]}
                )
            )
            contextual = 0.0
            if row["id"] in self.vectors and r["id"] in self.vectors:
                contextual = float(
                    np.asarray(self.vectors[row["id"]], dtype=np.float64)
                    @ np.asarray(self.vectors[r["id"]], dtype=np.float64)
                )
            learned = float(r["id"] in self.learned_links.get(row["id"], ()))
            scores = {
                "none": 0.0,
                "lexical": lexical,
                "contextual": contextual,
                "learned": learned,
                "graph": compatible * lexical,
                "fused": lexical + contextual + learned + 0.1 * compatible,
                "immediate": lexical + 0.2 * compatible,
                "strict": lexical * compatible,
                "deferred": lexical + contextual + learned + 0.1 * compatible,
            }
            scored.append(
                [
                    r["id"],
                    scores[self.binding_policy],
                    lexical,
                    contextual,
                    learned,
                    compatible,
                ]
            )
        scored.sort(key=lambda r: (-r[1], r[0]))
        return scored[: self.top_k], dict(
            retrieved=len(candidates),
            scanned=len(prior),
            bound=self.antecedent_limit,
            graph_scope="Native registration compatibility; no independent support",
            calibrated=False,
        )

    def prepare_operation(self, message, work, budget):
        budget.check()
        context_version = self.context_version(message.conversation_id)
        if work[4] != self.operation_contract:
            raise ValueError(
                "Pending operation contract changed; explicit invalidation required"
            )
        row = next(r for r in self.rows(message.message_id) if r["id"] == work[1])
        op, version = work[3], work[2]
        opid = identity("operation", work[1], version, op, work[4])
        atoms, remove, detail = [], [], {}
        if op == "represent":
            if self.encoder is not None:
                atoms, detail = self.encoder.attach(message, [row], budget)
                import numpy as np

                views = [
                    a
                    for a in atoms
                    if a[4] == self.encoder.contracts["mean-prefix"].identity
                ]
                if views:
                    self.vectors[row["id"]] = np.load(views[0][5], allow_pickle=False)
            else:
                detail = dict(
                    representation="SYMBOLIC_SOURCE",
                    encoder_forwards=0,
                    deferred_embedding=True,
                )
            atoms.append(
                [
                    "Proposal",
                    identity("representation", opid),
                    "REPRESENTATION",
                    row["id"],
                    self.encoder.contracts["mean-prefix"].identity
                    if self.encoder
                    else "SYMBOLIC_SOURCE",
                    "NOT_EVIDENCE",
                ]
            )
        elif op == "candidates":
            candidates, detail = self.candidates(message, row)
            atoms.append(
                [
                    "Proposal",
                    identity("candidates", opid),
                    "IDENTITY_CANDIDATES",
                    row["id"],
                    [version, candidates, "NIL", "UNRESOLVED"],
                    "UNCALIBRATED_NOT_SUPPORT",
                ]
            )
        elif op == "identity":
            matches = self._query(
                [
                    "Proposal",
                    V("p"),
                    "IDENTITY_CANDIDATES",
                    row["id"],
                    [version, V("c"), "NIL", "UNRESOLVED"],
                    V("s"),
                ],
                V("c"),
            )
            candidates = matches[0] if matches else []
            own = identity("local-referent", row["id"])
            atoms.append(
                ["Referent", own, message.conversation_id, row["id"], "PROVISIONAL_NIL"]
            )
            selected = None
            if candidates and self.binding_policy != "none":
                first = candidates[0]
                margin = first[1] - (candidates[1][1] if len(candidates) > 1 else 0)
                if self.binding_policy in {"lexical", "strict", "immediate"}:
                    accepted = first[2] == 1 and (
                        self.binding_policy != "strict" or first[5] == 1
                    )
                elif self.binding_policy == "learned":
                    accepted = first[4] == 1
                elif self.binding_policy == "contextual":
                    accepted = first[3] >= 0.8 and margin >= 0.05
                else:
                    accepted = (
                        (first[2] == 1 or first[4] == 1)
                        and first[5] == 1
                        and margin >= 0.1
                    )
                if accepted:
                    selected = first[0]
            for candidate in candidates:
                atoms.append(
                    [
                        "Hypothesis",
                        identity("identity-alternative", opid, candidate[0]),
                        row["id"],
                        candidate[0],
                        candidate[1],
                        "TENTATIVE_NOT_SUPPORT",
                        message.message_id,
                    ]
                )
            atoms += [
                [
                    "Hypothesis",
                    identity("nil", opid),
                    row["id"],
                    "NIL",
                    0.0,
                    "ALTERNATIVE_NOT_PROBABILITY",
                    message.message_id,
                ],
                [
                    "Proposal",
                    identity("binding", opid),
                    "IDENTITY_BINDING",
                    row["id"],
                    [version, selected or "UNRESOLVED", own],
                    "REVERSIBLE_NO_UNION",
                ],
            ]
            detail = dict(
                candidate=selected,
                status="TENTATIVE" if selected else "UNRESOLVED",
                permanent_merges=0,
            )
        elif op == "compose":
            doc = self.extractor.parse(message)
            rows = self.rows(message.message_id)
            refs, uncertain = {}, set()
            speaker = identity("speaker", message.conversation_id, message.source_id)
            atoms.append(
                [
                    "Referent",
                    speaker,
                    message.conversation_id,
                    message.source_id,
                    "SPEAKER",
                ]
            )
            for r in rows:
                if r["head"] is None or not set(r["kinds"]) & ENTITY:
                    continue
                token = doc[r["head"]]
                if r["components"] != [[token.idx, token.idx + len(token.text)]]:
                    continue
                ref = (
                    speaker
                    if token.lower_ in SELF
                    else identity("local-referent", r["id"])
                )
                refs[token.i] = ref
                if ref != speaker:
                    atoms.append(
                        [
                            "Referent",
                            ref,
                            message.conversation_id,
                            r["id"],
                            "PROVISIONAL_NIL",
                        ]
                    )
                    uncertain.add(ref)
            self._composition_trigger = row["head"]
            try:
                claims, remove = self._assertions(
                    message, doc, refs, uncertain, speaker
                )
            finally:
                self._composition_trigger = None
            remap = {
                identity("occurrence", message.message_id, r["components"]): r["id"]
                for r in rows
            }

            def rewrite(value):
                return (
                    [rewrite(v) for v in value]
                    if isinstance(value, list)
                    else remap.get(value, value)
                    if isinstance(value, str)
                    else value
                )

            atoms += rewrite(claims)
            detail = dict(
                native_claims=sum(a[0] == "Assertion" for a in atoms),
                unknown_arguments_preserved=True,
            )
        elif op == "relations":
            from .registration_relations import relation_candidates

            rows = self.rows(message.message_id)
            pairs, detail = relation_candidates(
                self.extractor.parse(message), rows, self.relation_policy, self.vectors
            )
            for a, b, channels in pairs:
                if a != row["id"]:
                    continue
                atoms.append(
                    [
                        "Proposal",
                        identity("document-relation", version, a, b),
                        "DOCUMENT_RELATION",
                        a,
                        [version, a, b, channels, "UNKNOWN"],
                        "UNVERIFIED_NOT_SUPPORT",
                    ]
                )
        elif op == "infer":
            events = self._query(
                ["Event", V("e"), message.message_id, "predicate:overheat"], V("e")
            )[:8]
            answers = []
            for event in events:
                budget.check()
                answer = self.space.pln(message.conversation_id, event)
                answers.append(
                    [event, answer["strength"], answer["confidence"], answer["stamps"]]
                )
            atoms.append(
                [
                    "Proposal",
                    identity("pln-refinement", opid),
                    "PLN_SUGGESTION",
                    row["id"],
                    answers,
                    "NOT_POSTERIOR_NOT_SUPPORT",
                ]
            )
            detail = dict(pln_queries=len(events))
        else:
            raise ValueError("Unknown refinement operation")
        budget.check()
        atoms.append(
            ["Refinement", opid, row["id"], version, op, "COMPLETED", canonical(detail)]
        )
        next_op = self._next(row, op)
        if next_op:
            atoms.append(["Work", row["id"], version, next_op, work[4], work[5]])
        return dict(
            id=opid,
            add=atoms,
            remove=[work, *remove],
            require=[["Active", version], ["Active", context_version], work],
            detail=detail,
            occurrence=row["id"],
            operation=op,
        )

    @staticmethod
    def _next(row, op):
        if op == "represent":
            return "candidates"
        if op == "candidates":
            return "identity"
        if op == "identity":
            return (
                "compose"
                if "PREDICATE_TRIGGER" in row["kinds"]
                else "relations"
                if set(row["kinds"]) & ENTITY
                else None
            )
        if op == "compose":
            return "relations"
        if op == "relations":
            return "infer" if "PREDICATE_TRIGGER" in row["kinds"] else None
        return None

    def _event_frames(self, doc):
        frames, detail = event_frames(doc)
        return [
            f
            for f in frames
            if self._composition_trigger is None
            or f["trigger"] == self._composition_trigger
        ], detail

    def _parse(self, message):
        # The retained composition builder checks its legacy occurrence keys;
        # all emitted evidence references are remapped before native publication.
        doc, rows, edges, detail = self.extractor.extract(message)
        rows = [
            dict(r, id=identity("occurrence", message.message_id, r["components"]))
            for r in rows
        ]
        return doc, rows, edges, detail

    def publish(self, ticket, budget):
        budget.check()
        return self.space.apply(
            ticket["id"], ticket["add"], ticket["remove"], require=ticket["require"]
        )

    def run(self, message, budget, max_stage=4):
        receipts = []
        started = time.perf_counter()
        registered = self.register(message, budget)
        receipts.append(
            dict(
                operation="register",
                seconds=time.perf_counter() - started,
                detail=registered,
            )
        )
        if max_stage == 0:
            return receipts
        while True:
            work = self.work(message.message_id)
            if not work:
                return receipts
            budget.reserve()
            turn = len(
                self._query(
                    [
                        ",",
                        [
                            "Occurrence",
                            V("o"),
                            message.message_id,
                            V("s"),
                            V("t"),
                            V("x"),
                        ],
                        [
                            "Refinement",
                            V("r"),
                            V("o"),
                            V("v"),
                            V("op"),
                            "COMPLETED",
                            V("p"),
                        ],
                    ],
                    V("r"),
                )
            )
            work.sort(key=lambda w: (OPS.index(w[3]), w[5], w[1]))
            if self.policy != "fifo" and turn % 4:
                relevance = {
                    p[3]
                    for p in self._query(
                        [
                            "Proposal",
                            V("p"),
                            "REFINEMENT_REQUEST",
                            V("o"),
                            V("x"),
                            "REQUESTED",
                        ]
                    )
                }
                work.sort(
                    key=lambda w: (
                        w[1] not in relevance,
                        0 if w[3] == "compose" else 1,
                        w[5],
                    )
                )
            started = time.perf_counter()
            ticket = self.prepare_operation(message, work[0], budget)
            result = self.publish(ticket, budget)
            receipts.append(
                dict(
                    operation=ticket["operation"],
                    occurrence=ticket["occurrence"],
                    seconds=time.perf_counter() - started,
                    commit=result,
                    detail=ticket["detail"],
                )
            )

    def completed_stage(self, message_id):
        if not self._query(
            ["Proposal", V("p"), "ATOM_CONTRACT", message_id, CONTRACT, V("s")]
        ):
            return -1
        return 0 if self.work(message_id) else 4


def source_version_from_native(pipeline, message_id):
    source = pipeline._query(
        ["Message", message_id, V("c"), V("s"), V("t"), V("x"), V("q")]
    )[0]
    return identity(
        "source-version", source[2], source[3], source[1], source[4], source[5]
    )
