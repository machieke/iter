"""Opt-in native typed selection, role-local alternatives and lazy relation frontiers."""

from __future__ import annotations

from .atom_pipeline import SELF
from .atomspace import identity, variable as V
from .lazy_grounding import LazyPipeline
from .registration_lattice import ENTITY
from .semantic_selection import CONTRACT, MentionRanker, select
from .semantic_neighborhoods import CONTRACT as NEIGHBOR_CONTRACT, neighbors


VECTOR_LIMIT = 4096


class JointPipeline(LazyPipeline):
    def __init__(
        self,
        space,
        extractor=None,
        *,
        selector="syntax",
        use_priors=False,
        predicate_model=None,
        predicate_features="linear",
        selected_budget=64,
        selection_factor=0.25,
        selection_model=None,
        composition="joint",
        neighborhood_budget=256,
        neighborhood_fanout=16,
        antecedent_limit=16,
        relation_policy="lazy",
        **kwargs,
    ):
        if composition not in {"independent", "joint"}:
            raise ValueError("Unknown composition policy")
        if antecedent_limit not in {8, 16, 32}:
            raise ValueError("Unadmitted identity bound")
        if neighborhood_budget not in {64, 128, 256, 512} or neighborhood_fanout != 16:
            raise ValueError("Unadmitted neighborhood bounds")
        from .semantic_neighborhoods import POLICIES

        if relation_policy not in POLICIES:
            raise ValueError("Unknown neighborhood policy")
        if relation_policy == "ranked" and selector != "none":
            raise ValueError("Frozen ranked control requires no-selection universe")
        self.identity_selection = kwargs.pop("identity_policy", "deferred")
        base_identity = (
            "lexical"
            if self.identity_selection == "selected"
            else "fused"
            if self.identity_selection == "joint"
            else self.identity_selection
        )
        super().__init__(
            space,
            extractor,
            antecedent_limit=max(16, antecedent_limit),
            relation_policy=relation_policy,
            identity_policy=base_identity,
            **kwargs,
        )
        self.antecedent_limit = antecedent_limit
        self.selector, self.selected_budget = selector, selected_budget
        self.use_priors = bool(use_priors)
        from .joint_relations import PredicateEvidence

        self.predicate_evidence = (
            PredicateEvidence(predicate_model, predicate_features)
            if predicate_model
            else None
        )
        self.selection_factor, self.composition = selection_factor, composition
        self.ranker = MentionRanker.load(selection_model) if selection_model else None
        self.neighborhood_budget, self.neighborhood_fanout = (
            neighborhood_budget,
            neighborhood_fanout,
        )

    def _remember_vectors(self, values, keep=()):
        # Cache retention is not semantic state. Retain the current bounded source
        # before evicting older reconstructible pools, including selection-only calls.
        self.vectors.update(values)
        for occurrence_id in dict.fromkeys([*values, *keep]):
            if occurrence_id in self.vectors:
                value = self.vectors.pop(occurrence_id)
                self.vectors[occurrence_id] = value
        while len(self.vectors) > VECTOR_LIMIT:
            self.vectors.pop(next(iter(self.vectors)))

    @property
    def operation_contract(self):
        return identity(
            "joint-refinement",
            super().operation_contract,
            CONTRACT,
            self.selector,
            self.use_priors,
            self.predicate_evidence.contract
            if self.predicate_evidence
            else "UNKNOWN_PREDICATE",
            self.selected_budget,
            self.selection_factor,
            self.ranker.contract if self.ranker else "syntax",
            self.composition,
            self.identity_selection,
            NEIGHBOR_CONTRACT,
            self.neighborhood_budget,
            self.neighborhood_fanout,
        )

    def selection(self, message_id):
        version = self.version(message_id)
        found = self._query(
            [
                ",",
                [
                    "Proposal",
                    V("p"),
                    "SELECTION_SNAPSHOT",
                    message_id,
                    [version, V("cv"), V("contract"), V("rows")],
                    "NOT_SUPPORT",
                ],
                ["Active", V("p")],
            ],
            [V("p"), V("rows")],
        )
        if len(found) > 1:
            raise ValueError("Multiple active selections")
        return found[0] if found else (None, [])

    def _enqueue_selection(self, message_id):
        rows = self.rows(message_id)
        if not rows or self.selection(message_id)[0]:
            return
        version = self.version(message_id)
        if self._query(
            [
                "Proposal",
                version,
                "EVIDENCE_VERSION",
                message_id,
                "withdraw-source",
                "ACTIVE_INPUT",
            ]
        ):
            return
        self.space.apply(
            identity("enqueue-selection", message_id, version, self.operation_contract),
            [["Work", rows[0]["id"], version, "select", self.operation_contract, -1]],
            require=[["Active", version]],
        )

    def register(self, message, budget):
        result = super().register(message, budget)
        self._enqueue_selection(message.message_id)
        if self.selection(message.message_id)[0]:
            requests = self._query(
                [
                    ",",
                    [
                        "Proposal",
                        V("p"),
                        "REFINEMENT_REQUEST",
                        V("o"),
                        message.conversation_id,
                        "REQUESTED",
                    ],
                    ["Occurrence", V("o"), message.message_id, V("s"), V("t"), V("x")],
                ],
                V("o"),
                limit=64,
            )
            for occurrence_id in requests:
                self.reactivate(message, occurrence_id)
        return result

    def reactivate(self, message, occurrence_id):
        marker, choices = self.selection(message.message_id)
        if marker is None or occurrence_id not in {r[0] for r in choices}:
            raise ValueError("Registered source-local occurrence required")
        version = self.version(message.message_id)
        receipt = identity(
            "reactivation", occurrence_id, version, self.operation_contract
        )
        if self._query(["Delta", receipt, V("h")]):
            return dict(replayed=True)
        selected = [r for r in choices if r[1] == "SELECTED"]
        target = next(r for r in choices if r[0] == occurrence_id)
        victim = None
        if (
            target[1] != "SELECTED"
            and len(selected) >= self.selected_budget
            and self.selector != "none"
        ):
            victim = min(selected, key=lambda r: (r[2], r[0]))[0]
        revised = [
            [r[0], "SELECTED", r[2], "EXPLICIT_REFINEMENT_REQUEST"]
            if r[0] == occurrence_id
            else [r[0], "DEFERRED", r[2], "ACTIVE_BUDGET_EVICTION"]
            if r[0] == victim
            else r
            for r in choices
        ]
        snapshot = identity("reactivated-selection", marker, receipt)
        pending = self.work(message.message_id)
        rows = self.rows(message.message_id)
        atoms = [
            [
                "Proposal",
                snapshot,
                "SELECTION_SNAPSHOT",
                message.message_id,
                [
                    version,
                    self.context_version(message.conversation_id),
                    self.operation_contract,
                    revised,
                ],
                "NOT_SUPPORT",
            ],
            ["Active", snapshot],
        ]
        if not any(w[1] == occurrence_id for w in pending):
            atoms.append(
                [
                    "Work",
                    occurrence_id,
                    version,
                    "represent",
                    self.operation_contract,
                    next(i for i, r in enumerate(rows) if r["id"] == occurrence_id),
                ]
            )
        # Completed operation identities remain replay-safe; a request is attention,
        # not authorization to manufacture new evidence or revive retired support.
        removals = [["Active", marker], *[w for w in pending if w[1] == victim]]
        result = self.space.apply(
            receipt, atoms, removals, require=[["Active", marker], ["Active", version]]
        )
        if victim:
            self.vectors.pop(victim, None)
        return result

    def invalidate(self, message_id, evidence_id, *, reenter=True):
        old, _ = self.selection(message_id)
        version = super().invalidate(message_id, evidence_id, reenter=reenter)
        if old:
            self.space.apply(
                identity("retire-selection", old, version),
                [],
                [["Active", old]],
                require=[["Active", version]],
            )
        if reenter:
            self._enqueue_selection(message_id)
        return version

    def state(self, message_id, limit=64):
        # The parent state vocabulary predates selection/frontier operations.
        version = self.version(message_id)
        _, choices = self.selection(message_id)
        choices = {r[0]: r for r in choices}
        pending = {w[1]: w[3] for w in self.work(message_id)}
        return [
            dict(
                occurrence=r["id"],
                spans=r["components"],
                kinds=r["kinds"],
                selected=choices.get(r["id"], [None, "PENDING"])[1],
                reason=choices.get(r["id"], [None, None, None, "AWAIT_SELECTION"])[3],
                score=choices.get(r["id"], [None, None, None])[2],
                state="REGISTERED"
                if not choices
                else "WORKING"
                if r["id"] in pending
                else "EPISODIC",
                pending=pending.get(r["id"]),
                evidence_version=version,
            )
            for r in self.rows(message_id)[:limit]
        ]

    def select_work(self, message, work, turn):
        selection = [w for w in work if w[3] == "select"]
        return selection[0] if selection else super().select_work(message, work, turn)

    def _ticket(
        self, message, work, atoms, detail, remove=None, require=None, next_work=None
    ):
        cv = self.context_version(message.conversation_id)
        opid = identity(
            "joint-operation",
            work,
            cv,
            self.selection(message.message_id)[0] if work[3] != "select" else "INITIAL",
        )
        atoms = [
            *atoms,
            [
                "Refinement",
                opid,
                work[1],
                work[2],
                work[3],
                "COMPLETED",
                [work[4], cv, "NO_NEW_INDEPENDENT_SUPPORT"],
            ],
        ]
        if next_work:
            atoms.append(next_work)
        return dict(
            id=opid,
            add=atoms,
            remove=[work, *(remove or [])],
            require=[["Active", work[2]], ["Active", cv], work, *(require or [])],
            absent=[],
            detail=detail,
            occurrence=work[1],
            operation=work[3],
        )

    def prepare_operation(self, message, work, budget):
        budget.check()
        if work[4] != self.operation_contract:
            raise ValueError(
                "Pending operation contract changed; explicit invalidation required"
            )
        rows = self.rows(message.message_id)
        marker, choices = self.selection(message.message_id)
        if work[3] == "select":
            doc = self.extractor.parse(message)
            cost, views = {}, []
            if self.ranker and self.ranker.contextual:
                if self.encoder is None:
                    raise ValueError("Contextual selector requires its encoder")
                outputs, cost = self.encoder.encode(message.content, rows, budget)
                self._remember_vectors(
                    {r["id"]: v for r, v in zip(rows, outputs["mean-prefix"])}
                )
            prior_scores = {}
            context_words = {t.lower_ for t in doc}
            priors = self.space.atoms("Prior")[:128] if self.use_priors else []
            aliases = self.space.atoms("Alias")[:1024]
            for r in rows:
                concepts = {
                    a[1] for a in aliases if a[2].casefold() == r["surface"].casefold()
                }
                prior_scores[r["id"]] = min(
                    1.0,
                    sum(
                        0.25
                        for prior in priors
                        if prior[1] in concepts
                        and prior[2].startswith("context-word:")
                        and prior[2].split(":", 1)[1] in context_words
                    ),
                )
            selected, unary, edges, detail = select(
                doc,
                rows,
                ranker=self.ranker,
                vectors=self.vectors,
                method=self.selector,
                budget=self.selected_budget,
                factor=self.selection_factor,
                prior=prior_scores,
            )
            selected = set(selected)
            if self.encoder is not None:
                views, pooling = self.encoder.attach(
                    message, [r for r in rows if r["id"] in selected], budget
                )
                cost["selected_pooling"] = pooling
            snapshot = identity(
                "selection-snapshot", message.message_id, work[2], work[4]
            )
            values = [
                [
                    r["id"],
                    "SELECTED" if r["id"] in selected else "DEFERRED",
                    float(s),
                    "TYPED_OBJECTIVE"
                    if r["id"] in selected
                    else "BUDGET_OR_COMPETITION",
                ]
                for r, s in zip(rows, unary)
            ]
            factors = [e for e in edges if e[3] != 0][:2048]
            atoms = [
                *views,
                [
                    "Proposal",
                    snapshot,
                    "SELECTION_SNAPSHOT",
                    message.message_id,
                    [
                        work[2],
                        self.context_version(message.conversation_id),
                        work[4],
                        values,
                    ],
                    "NOT_SUPPORT",
                ],
                ["Active", snapshot],
                ["Active", identity("relation-count", work[2], work[4], 0)],
                [
                    "Proposal",
                    identity("factors", snapshot),
                    "TYPED_FACTORS",
                    message.message_id,
                    [work[2], factors, len(edges), len(factors)],
                    "DEFEASIBLE_NOT_SUPPORT",
                ],
                [
                    "Proposal",
                    identity("tiers", snapshot),
                    "MEMORY_TIERS",
                    message.message_id,
                    [
                        "REGISTERED",
                        len(rows),
                        "WORKING",
                        len(selected),
                        "EPISODIC_HISTORY_RETAINED",
                    ],
                    "LOGICAL_ONLY",
                ],
            ]
            detail["representation"] = cost
            detail["prior_scores_nonzero"] = sum(v != 0 for v in prior_scores.values())
            return self._ticket(
                message,
                work,
                atoms,
                detail,
                require=[] if marker is None else [["Active", marker]],
                remove=[] if marker is None else [["Active", marker]],
            )
        if marker is None:
            raise ValueError("Selection must precede interpretation")
        selected = {c[0] for c in choices if c[1] == "SELECTED"}
        if work[1] not in selected:
            return self._ticket(
                message,
                work,
                [],
                dict(status="DEFERRED", registered_retained=True),
                require=[["Active", marker]],
            )
        if work[3] == "relations":
            return self._neighborhood(message, work, rows, choices, marker, budget)
        if work[3] == "represent" and self.encoder is not None:
            self._restore_vectors([r for r in rows if r["id"] == work[1]])
            if work[1] in self.vectors:
                return self._ticket(
                    message,
                    work,
                    [],
                    dict(representation="NATIVE_VIEW_REUSED", encoder_forwards=0),
                    require=[["Active", marker]],
                    next_work=[
                        "Work",
                        work[1],
                        work[2],
                        "candidates",
                        work[4],
                        work[5],
                    ],
                )
        ticket = super().prepare_operation(message, work, budget)
        old_id = ticket["id"]
        ticket["id"] = identity("selected-operation", old_id, marker)
        for atom in ticket["add"]:
            if atom[0] == "Refinement" and atom[1] == old_id:
                atom[1] = ticket["id"]
        ticket["require"].append(["Active", marker])
        return ticket

    def candidates(self, message, row):
        if self.identity_selection not in {"selected", "joint"}:
            return super().candidates(message, row)
        from .joint_identity import rank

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
        prior, selected = [], set()
        for m in sorted(messages, key=lambda a: (a[4], a[6], a[1])):
            if m[4] > message.timestamp:
                continue
            _, choices = self.selection(m[1])
            selected.update(c[0] for c in choices if c[1] == "SELECTED")
            prior.extend(
                r
                for r in self.rows(m[1])
                if set(r["kinds"]) & ENTITY
                and (
                    m[1] != message.message_id
                    or r["components"][0][0] < row["components"][0][0]
                )
            )
        self._restore_vectors(
            [row, *[r for r in prior if r["id"] in selected][-self.antecedent_limit :]]
        )
        rankings, _, cost = rank(
            row,
            prior,
            self.vectors,
            self.learned_links,
            self.identity_selection,
            self.antecedent_limit,
            selected,
            self.top_k,
        )
        return rankings, cost

    def role_candidates(self, rows, head, chosen):
        alternatives = [
            r for r in rows if r["head"] == head and set(r["kinds"]) & ENTITY
        ]
        return (
            [r for r in alternatives if r["id"] in chosen]
            if self.composition == "independent"
            else alternatives
        )

    def role_unary(self, row, token, chosen, scores):
        return (
            scores.get(row["id"], 0)
            + 0.25 * (row["id"] in chosen)
            + float(row["components"] == [[token.idx, token.idx + len(token.text)]])
        )

    def _assertions(self, message, doc, refs, uncertain, speaker):
        _, choices = self.selection(message.message_id)
        chosen = {c[0] for c in choices if c[1] == "SELECTED"}
        scores = {c[0]: c[2] for c in choices}
        rows = self.rows(message.message_id)
        extra, resolved = [], {}
        binding_dependencies = set()
        role_dependencies = {}
        from .joint_constraints import role_assignment

        frames, _ = self._event_frames(doc)
        heads = list(dict.fromkeys(i for f in frames for _, i in f["roles"]))[:16]
        groups, role_scores = [], {}
        for head in heads:
            token = doc[head]
            alternatives = self.role_candidates(rows, head, chosen)
            for r in alternatives:
                role_scores[r["id"]] = self.role_unary(r, token, chosen, scores)
            groups.append(
                sorted(alternatives, key=lambda r: (-role_scores[r["id"]], r["id"]))[:8]
            )
        span_method = getattr(self, "span_composition", self.composition)
        assigned, receipt = role_assignment(groups, role_scores, span_method)
        extra.append(
            [
                "Proposal",
                identity(
                    "joint-frame-assignment",
                    message.message_id,
                    self.version(message.message_id),
                    self._composition_trigger,
                ),
                "JOINT_ASSIGNMENT",
                message.message_id,
                [
                    self.version(message.message_id),
                    self._composition_trigger
                    if self._composition_trigger is not None
                    else -1,
                    [[h, r["id"] if r else "UNKNOWN"] for h, r in zip(heads, assigned)],
                    receipt["solver"],
                    receipt["objective"],
                    receipt["expansions"],
                    receipt["possible_assignments"],
                ],
                "DEFEASIBLE_NOT_SUPPORT",
            ]
        )
        for head, alternatives, best in zip(heads, groups, assigned):
            token = doc[head]
            ranked = alternatives
            if best is None:
                continue
            if not ranked:
                continue
            ref = (
                speaker
                if token.lower_ in SELF
                else identity("local-referent", best["id"])
            )
            contracts16 = getattr(self, "contracts16", None)
            if contracts16 and contracts16["contextual_references"]:
                from .contextual_binding import reference

                ref, provenance, dependencies = reference(
                    self, message, doc, token, best, ref
                )
                extra.extend(provenance)
                binding_dependencies.update(dependencies)
                role_dependencies.setdefault(ref, set()).update(dependencies)
            resolved[head] = ref
            extra += [
                [
                    "Referent",
                    ref,
                    message.conversation_id,
                    best["id"],
                    "PROVISIONAL_NIL",
                ],
                [
                    "Reference",
                    best["id"],
                    ref,
                    "ROLE_LOCAL_NOT_EQUALITY",
                    message.message_id,
                ],
                [
                    "Proposal",
                    identity(
                        "role-activation",
                        message.message_id,
                        head,
                        self.version(message.message_id),
                    ),
                    "ROLE_ACTIVATION",
                    best["id"],
                    [
                        self.version(message.message_id),
                        head,
                        [r["id"] for r in ranked],
                        "UNKNOWN",
                        span_method,
                    ],
                    "NOT_INDEPENDENT_SUPPORT",
                ],
            ]
            # Bind the exact observed head to the role-local referent for head readback.
            heads = [
                r
                for r in alternatives
                if r["components"] == [[token.idx, token.idx + len(token.text)]]
            ]
            for r in heads:
                extra.append(
                    ["Reference", r["id"], ref, "ROLE_HEAD_ONLY", message.message_id]
                )
        claims, remove = super()._assertions(
            message, doc, resolved, set(resolved.values()) - {speaker}, speaker
        )
        if getattr(self, "contracts17", False):
            from .contextual_revision import contains, capture_bases

            propositions = {a[1]: a[3] for a in claims if a[0] == "Proposition"}
            assertions = {a[1]: a[3] for a in claims if a[0] == "Assertion"}
            for support in [a for a in claims if a[0] == "Support"]:
                expr = propositions[assertions[support[2]]]
                needed = {self.version(message.message_id)}
                for ref, dependencies in role_dependencies.items():
                    if contains(expr, ref):
                        needed.update(dependencies)
                extra.extend(["DependsOn", support[1], v] for v in sorted(needed))
            extra.extend(capture_bases(self, message, extra + claims))
        elif binding_dependencies:
            extra.extend(
                ["DependsOn", a[1], version]
                for a in claims
                if a[0] == "Support"
                for version in sorted(binding_dependencies)
            )
        if getattr(self, "contracts16", None):
            known = {a[1] for a in self.space.atoms("Referent")}
            unique = []
            for atom in extra:
                if atom[0] == "Referent":
                    if atom[1] in known:
                        continue
                    known.add(atom[1])
                unique.append(atom)
            extra = unique
        return [
            *[a for a in extra if not (a[0] == "Referent" and a[1] == speaker)],
            *claims,
        ], remove

    def _neighborhood(self, message, work, rows, choices, marker, budget):
        row = next(r for r in rows if r["id"] == work[1])
        cursor = max(0, work[5] // 10000)
        key = identity("frontier", work[1], work[2], work[4], marker)
        state = self._query(
            ["Proposal", key, "RELATION_FRONTIER", work[1], V("queue"), "NOT_SUPPORT"],
            V("queue"),
        )
        atoms, remove, guards = [], [], [["Active", marker]]
        detail = dict(cursor=cursor, budget=self.neighborhood_budget)
        if state:
            queue = state[0]
            cursor_id = identity("frontier-cursor", key, cursor)
            guards.append(["Active", cursor_id])
            remove.append(["Active", cursor_id])
        else:
            active = {c[0] for c in choices if c[1] == "SELECTED"}
            self._restore_vectors([r for r in rows if r["id"] in active])
            # Reconstruct missing source pools after cache loss; zero features are
            # never substituted for a contextual neighborhood that had real pools.
            if self.encoder is not None:
                missing = [r for r in rows if r["id"] not in self.vectors]
                if missing:
                    outputs, restoration = self.encoder.encode(
                        message.content, missing, budget
                    )
                    self._remember_vectors(
                        {r["id"]: v for r, v in zip(missing, outputs["mean-prefix"])},
                        keep=[r["id"] for r in rows],
                    )
                    detail["context_restoration"] = restoration
            if self.relation_policy == "lazy":
                queue, counts = (
                    neighbors(
                        self.extractor.parse(message),
                        rows,
                        work[1],
                        vectors=self.vectors,
                        unary={c[0]: c[2] for c in choices},
                        fanout=self.neighborhood_fanout,
                    )
                    if set(row["kinds"]) & ENTITY
                    else ([], {})
                )
            else:
                from .semantic_neighborhoods import candidates

                plan_id = identity("neighborhood-plan", work[2], work[4], marker)
                plans = self._query(
                    [
                        "Proposal",
                        plan_id,
                        "NEIGHBORHOOD_PLAN",
                        message.message_id,
                        V("pairs"),
                        "NOT_SUPPORT",
                    ],
                    V("pairs"),
                )
                if plans:
                    pairs, counts = plans[0], {"native_plan_reused": True}
                else:
                    pairs, counts = candidates(
                        self.extractor.parse(message),
                        rows,
                        [c[0] for c in choices if c[1] == "SELECTED"],
                        vectors=self.vectors,
                        unary={c[0]: c[2] for c in choices},
                        policy=self.relation_policy,
                        limit=self.neighborhood_budget,
                    )
                    pairs = [list(t) for t in pairs]
                    atoms.append(
                        [
                            "Proposal",
                            plan_id,
                            "NEIGHBORHOOD_PLAN",
                            message.message_id,
                            pairs,
                            "NOT_SUPPORT",
                        ]
                    )
                queue = [[a, b, ch, 0.0] for a, b, ch in pairs if a == work[1]]
            queue = [list(p) for p in queue]
            detail.update(counts)
            atoms.append(
                ["Proposal", key, "RELATION_FRONTIER", work[1], queue, "NOT_SUPPORT"]
            )
        existing = self._query(
            [
                "Proposal",
                V("p"),
                "DOCUMENT_RELATION",
                V("a"),
                [work[2], V("aa"), V("b"), V("channels"), "UNKNOWN"],
                "UNVERIFIED_NOT_SUPPORT",
            ],
            [V("aa"), V("b")],
        )
        visited = {tuple(p) for p in existing}
        counter = ["Active", identity("relation-count", work[2], work[4], len(visited))]
        guards.append(counter)
        next_work = None
        if cursor < len(queue) and len(visited) < self.neighborhood_budget:
            a, b, channels, score = queue[cursor]
            if (a, b) not in visited:
                atoms.append(
                    [
                        "Proposal",
                        identity("document-relation", work[2], a, b),
                        "DOCUMENT_RELATION",
                        a,
                        [work[2], a, b, channels, "UNKNOWN"],
                        "UNVERIFIED_NOT_SUPPORT",
                    ]
                )
            if (a, b) not in visited:
                if self.predicate_evidence is not None:
                    byid = {r["id"]: r for r in rows}
                    proposals, predicate_cost = self.predicate_evidence.propose(
                        message,
                        self.extractor.parse(message),
                        byid[a],
                        byid[b],
                        self.encoder,
                        budget,
                    )
                    atoms.extend(proposals)
                    detail["predicate_evidence"] = predicate_cost
                remove.append(counter)
                atoms.append(
                    [
                        "Active",
                        identity("relation-count", work[2], work[4], len(visited) + 1),
                    ]
                )
            detail.update(
                duplicate=(a, b) in visited,
                unique_before=len(visited),
                score=float(score),
            )
            if cursor + 1 < len(queue) and len(visited) + 1 < self.neighborhood_budget:
                atoms.append(["Active", identity("frontier-cursor", key, cursor + 1)])
                next_work = [*work[:5], work[5] + 10000]
        if next_work is None and "PREDICATE_TRIGGER" in row["kinds"]:
            next_work = [*work[:3], "infer", work[4], work[5] % 10000]
        budget.check()
        return self._ticket(message, work, atoms, detail, remove, guards, next_work)
