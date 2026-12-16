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
        self.resolver = None
        self.costs = {}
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
                max_counts={"Work": 32768},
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
        from .registration_relations import CANDIDATE_CONTRACT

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
            CANDIDATE_CONTRACT,
            self.resolver.contract if self.resolver is not None else "no-resolver",
        )

    def state(self, message_id, limit=64):
        version = self.version(message_id)
        work = {w[1]: w for w in self.work(message_id) if w[2] == version}
        rows = self.rows(message_id)
        invalidated = set(
            self._query(
                [
                    "Refinement",
                    V("r"),
                    V("o"),
                    version,
                    "invalidate",
                    "INVALIDATED",
                    V("p"),
                ],
                V("o"),
            )
        )
        invalidated.difference_update(
            self._query(
                ["Refinement", V("r"), V("o"), version, V("op"), "COMPLETED", V("p")],
                V("o"),
            )
        )
        return [
            dict(
                occurrence=r["id"],
                spans=r["components"],
                kinds=r["kinds"],
                state=STATES[work[r["id"]][3]]
                if r["id"] in work
                else "INVALIDATED"
                if r["id"] in invalidated
                else "REFINED",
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
        if getattr(self, "contracts16", None):
            remove.extend(self.dependent_removals(old))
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
        add += [self.retired(evidence) for evidence in support]
        if getattr(self, "contracts17", False):
            from .contextual_revision import withdrawal_work

            recovery, retired = withdrawal_work(self, old)
            add.extend(recovery)
            remove.extend(retired)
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

    @staticmethod
    def retired(evidence):
        return [
            "Proposal",
            identity("retired-support", evidence),
            "RETIRED_SUPPORT",
            evidence,
            "EXPLICIT_WITHDRAWAL",
            "HISTORY_ONLY",
        ]

    def withdraw(self, message_id):
        return dict(
            version=self.invalidate(message_id, "withdraw-source", reenter=False)
        )

    def _revision_commit(self, message, delta_id, adds, removes):
        context = self.context_version(message.conversation_id)
        evidence = [a[1] for a in removes if a[0] == "Active"]
        return self.space.apply(
            delta_id,
            [*adds, *[self.retired(e) for e in evidence]],
            removes,
            require=[["Active", context], *[["Active", e] for e in evidence]],
        )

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
        from .identity_ranking import rank_candidates

        self._restore_vectors([row, *prior[-self.antecedent_limit :]])
        return rank_candidates(
            row,
            prior,
            self.vectors,
            self.learned_links,
            self.binding_policy,
            self.antecedent_limit,
            self.top_k,
        )

    def _restore_vectors(self, rows):
        if self.encoder is None:
            return
        from .atom_views import read_vector

        contract = self.encoder.contracts["mean-prefix"].identity
        for row in rows:
            if row["id"] in self.vectors:
                continue
            views = self._query(
                ["View", V("v"), row["id"], contract, V("path"), V("sha")]
            )
            if views:
                self.vectors[row["id"]] = read_vector(views[0])
        while len(self.vectors) > 4096:
            del self.vectors[next(iter(self.vectors))]

    def prepare_operation(self, message, work, budget):
        budget.check()
        context_version = self.context_version(message.conversation_id)
        if work[4] != self.operation_contract:
            raise ValueError(
                "Pending operation contract changed; explicit invalidation required"
            )
        row = next(r for r in self.rows(message.message_id) if r["id"] == work[1])
        op, version = work[3], work[2]
        opid = identity("operation", work[1], version, op, work[4], context_version)
        atoms, remove, detail = [], [], {}
        if op == "represent":
            if self.encoder is not None:
                atoms, detail = self.encoder.attach(message, [row], budget)
                import numpy as np

                views = [
                    a
                    for a in atoms
                    if a[3] == self.encoder.contracts["mean-prefix"].identity
                ]
                if views:
                    self.vectors[row["id"]] = np.load(views[0][4], allow_pickle=False)
                    while len(self.vectors) > 4096:
                        del self.vectors[next(iter(self.vectors))]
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
            resolver_receipt = None
            if self.resolver is not None:
                self.learned_links, resolver_receipt = self.resolver.predict(
                    message, self.rows(message.message_id), budget
                )
            candidates, detail = self.candidates(message, row)
            if resolver_receipt is not None:
                detail["resolver"] = {
                    k: v for k, v in resolver_receipt.items() if k != "raw_clusters"
                }
            atoms.append(
                [
                    "Proposal",
                    identity("candidates", opid),
                    "IDENTITY_CANDIDATES",
                    row["id"],
                    [version, context_version, candidates, "NIL", "UNRESOLVED"],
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
                    [version, context_version, V("c"), "NIL", "UNRESOLVED"],
                    V("s"),
                ],
                V("c"),
            )
            candidates = matches[0] if matches else self.candidates(message, row)[0]
            own = identity("local-referent", row["id"])
            atoms.append(
                ["Referent", own, message.conversation_id, row["id"], "PROVISIONAL_NIL"]
            )
            atoms.append(
                [
                    "Reference",
                    row["id"],
                    own,
                    "OCCURRENCE_LOCAL_ONLY",
                    message.message_id,
                ]
            )
            atoms.append(
                [
                    "Proposal",
                    identity("mention-v12", opid),
                    "MENTION_V1",
                    message.message_id,
                    [
                        message.message_id,
                        row["id"],
                        own,
                        row["lexical"],
                        row["entity_type"],
                        row["number"],
                        "UNKNOWN",
                        row["sentence"],
                        "UNKNOWN",
                        "NEW_OR_NIL",
                    ],
                    "OBSERVED_UNCOMMITTED",
                ]
            )
            concepts = {a[1]: a for a in self.space.atoms("Concept")}
            matches = [
                a[1]
                for a in self.space.atoms("Alias")
                if a[2].casefold() == row["lexical"]
                and a[1] in concepts
                and (
                    concepts[a[1]][3] == "EXISTING"
                    or concepts[a[1]][4] == message.conversation_id
                )
            ]
            for concept in matches:
                atoms.append(
                    [
                        "Hypothesis",
                        identity("registered-type", opid, concept),
                        own,
                        concept,
                        1.0,
                        "UNCALIBRATED_SCORE",
                        message.message_id,
                    ]
                )
            from .identity_ranking import choose_candidate

            selected = choose_candidate(candidates, self.binding_policy)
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
        evidence = {a[1] for a in atoms if a[0] == "Support"}
        retired = {e for e in evidence if self._query(self.retired(e))}
        atoms = [a for a in atoms if not (a[0] == "Active" and a[1] in retired)]
        atoms += [self.retired(a[1]) for a in remove if a[0] == "Active"]
        atoms.append(
            [
                "Refinement",
                opid,
                row["id"],
                version,
                op,
                "COMPLETED",
                [work[4], context_version, "NO_NEW_INDEPENDENT_SUPPORT"],
            ]
        )
        next_op = self._next(row, op)
        if next_op:
            atoms.append(["Work", row["id"], version, next_op, work[4], work[5]])
        return dict(
            id=opid,
            add=atoms,
            remove=[work, *remove],
            require=[["Active", version], ["Active", context_version], work],
            absent=[self.retired(e) for e in evidence - retired],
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
            ticket["id"],
            ticket["add"],
            ticket["remove"],
            require=ticket["require"],
            absent=ticket["absent"],
        )

    def select_work(self, message, work, turn):
        ordered = sorted(work, key=lambda w: (OPS.index(w[3]), w[5], w[1]))
        if self.policy == "fifo" or turn % 4 == 0:
            return ordered[0]
        if self.policy == "random":
            return min(work, key=lambda w: identity("random-priority", 12, turn, w))
        rows = {r["id"]: r for r in self.rows(message.message_id)}
        relevant = set(
            self._query(
                [
                    "Proposal",
                    V("p"),
                    "REFINEMENT_REQUEST",
                    V("o"),
                    message.conversation_id,
                    "REQUESTED",
                ],
                V("o"),
            )
        )
        costs = self._query(
            [
                "Proposal",
                V("p"),
                "OPERATION_COST",
                message.conversation_id,
                V("v"),
                "OPERATIONAL_NOT_SUPPORT",
            ],
            V("v"),
        )
        means = {
            op: sum(v[1] for v in costs if v[0] == op)
            / max(1, sum(v[0] == op for v in costs))
            for op in OPS
        }

        def score(w):
            kinds = set(rows[w[1]]["kinds"])
            salience = (
                1
                + 2 * bool(kinds & {"ENTITY", "PROPN"})
                + bool(kinds & {"ARGUMENT_HEAD"})
            )
            if self.policy in {"event", "graph"}:
                salience += 4 * ("PREDICATE_TRIGGER" in kinds)
            if self.policy in {"task", "priority"}:
                salience += 12 * (w[1] in relevant) + 2 * ("PREDICATE_TRIGGER" in kinds)
            if self.policy == "oracle":
                salience += 30 * (w[1] in relevant)
            return (-salience / max(0.001, means[w[3]]), w[5], w[1])

        return min(work, key=score)

    def run(self, message, budget, max_stage=4):
        if max_stage not in {0, 4}:
            raise ValueError(
                "Lazy refinement uses operation budgets; max_stage must be 0 or 4"
            )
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
        from .operation_reads import operation_reads

        while True:
            with operation_reads(self, message, None):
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
                chosen = self.select_work(message, work, turn)
                started = time.perf_counter()
                ticket = self.prepare_operation(message, chosen, budget)
            result = self.publish(ticket, budget)
            elapsed = time.perf_counter() - started
            if not result.get("replayed"):
                self.space.apply(
                    identity("operation-cost", ticket["id"]),
                    [
                        [
                            "Proposal",
                            identity("operation-cost", ticket["id"]),
                            "OPERATION_COST",
                            message.conversation_id,
                            [ticket["operation"], elapsed],
                            "OPERATIONAL_NOT_SUPPORT",
                        ]
                    ],
                )
            receipts.append(
                dict(
                    operation=ticket["operation"],
                    occurrence=ticket["occurrence"],
                    seconds=time.perf_counter() - started,
                    commit=result,
                    detail=ticket["detail"],
                )
            )

    def revise(self, message, assertion_id, *, roles=None, scope=None, budget=None):
        """Explicit source-authorized revision of one active event, with history.

        This API is a mechanics contract, not a claim that arbitrary corrections
        can be resolved from language. The caller must identify the target.
        """
        from .scheduling import Budget

        budget = budget or Budget(30, 2)
        budget.reserve()
        request_id = identity("revision-request", message.message_id, assertion_id)
        payload = canonical([roles or {}, scope or {}])
        previous = self.space.query(
            [
                "Proposal",
                request_id,
                "REVISION_REQUEST",
                message.message_id,
                V("payload"),
                "EXPLICIT_TARGET",
            ],
            V("payload"),
            limit=1,
        )
        if previous:
            self.run(message, budget, 0)
            if previous != [payload]:
                raise ValueError("Revision request identity is immutable")
            return dict(replayed=True)
        messages = {a[1]: a for a in self.space.atoms("Message")}
        current = [
            c
            for c in self.current_claims(message.conversation_id)
            if c["assertion"][1] == assertion_id
        ]
        if len(current) != 1 or message.source_id.endswith(":unspecified"):
            raise ValueError(
                "Revision requires a unique active assertion and declared source"
            )
        old = current[0]
        old_message = messages[old["assertion"][2]]
        if (
            old_message[3] != message.source_id
            or old_message[2] != message.conversation_id
        ):
            raise ValueError(
                "Revision source/context does not own original observation"
            )
        self.run(message, budget, 0)
        expr = [
            old["expression"][0],
            old["expression"][1],
            *[list(a) for a in old["expression"][2:]],
        ]
        roles = roles or {}
        scope = scope or {}
        names = {a[1] for a in expr[2:] if a[1] != "event"}
        if not set(roles) <= names:
            raise ValueError("Revision cannot invent roles or change event identity")
        known = {a[1] for a in self.space.atoms("Referent")} | {"UNKNOWN"}
        for arg in expr[2:]:
            if arg[1] in roles:
                if roles[arg[1]] not in known:
                    raise ValueError(
                        "Revised argument must be a native referent or UNKNOWN"
                    )
                arg[2] = roles[arg[1]]
        fields = [
            "speaker",
            "polarity",
            "modality",
            "temporal",
            "attribution",
            "quotation",
        ]
        if not set(scope) <= set(fields):
            raise ValueError("Unknown revision scope field")
        values = [scope.get(k, v) for k, v in zip(fields, old["assertion"][4:])]
        if values[0] not in known:
            raise ValueError("Revised attribution requires a native source referent")
        prop = identity("proposition", message.message_id, expr)
        aid = identity("assertion", prop, values)
        evidence = identity("evidence", message.message_id, prop, values)
        from .registration_lattice import registered_occurrence

        own = registered_occurrence(
            message, [[0, len(message.content)]], ["EXPLICIT_REVISION_SOURCE"]
        )
        adds = [
            *occurrence_atoms(own, CONTRACT),
            ["Proposition", prop, message.message_id, expr],
            ["Assertion", aid, message.message_id, prop, *values],
            ["Evidence", evidence, message.message_id, own["id"]],
            [
                "Support",
                evidence,
                aid,
                message.message_id,
                identity(
                    "source-observation",
                    message.conversation_id,
                    message.source_id,
                    message.content,
                ),
                "EXPLICIT_TARGETED_REVISION",
            ],
            ["Active", evidence],
            ["Supersedes", aid, assertion_id, "EXPLICIT_SOURCE_SCOPED_REVISION"],
            [
                "Proposal",
                request_id,
                "REVISION_REQUEST",
                message.message_id,
                payload,
                "EXPLICIT_TARGET",
            ],
        ]
        removes = [
            ["Active", old["evidence"]],
            *self.dependent_removals(old["evidence"]),
        ]
        budget.check()
        return self._revision_commit(
            message,
            identity(
                "targeted-revision", message.message_id, assertion_id, roles, scope
            ),
            adds,
            removes,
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
