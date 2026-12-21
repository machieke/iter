"""Bounded contextual atomization whose semantic state is queried from PeTTa."""

from __future__ import annotations

import re
import time

from .atom_lattice import LatticeExtractor, occurrence, occurrence_atoms
from .atomspace import canonical, identity, variable as V

SIGNATURES = {
    "owns": ["owner", "possessed"],
    "overheat": ["event", "participant"],
    "visit": ["event", "agent", "participant", "destination"],
    "leak": ["event", "participant"],
    "stalk": ["event", "agent", "patient"],
    "say": ["event", "speaker", "content"],
    "think": ["event", "thinker", "content"],
    "disagree": ["event", "speaker", "content"],
    "motivates": ["cause", "effect"],
    "kinship": ["person", "relative", "kind"],
    "possessive": ["associated", "head"],
}
PRONOUNS = {"it", "its", "they", "them", "their", "he", "him", "his", "she", "her"}
SELF = {"i", "me", "my", "mine", "we", "our", "us"}


def seed_atoms():
    return [
        ["Concept", "concept:vehicle", "Vehicle", "EXISTING", "seed"],
        ["Concept", "concept:animal", "Animal", "EXISTING", "seed"],
        ["Alias", "concept:vehicle", "Jaguar"],
        ["Alias", "concept:animal", "jaguar"],
        ["Prior", "concept:vehicle", "context-word:garage", "authored-seed", "GIVEN"],
        ["Prior", "concept:animal", "context-word:prey", "authored-seed", "GIVEN"],
        *[
            ["Predicate", "predicate:" + name, 1, ["Roles", *roles], "CONTEXTUAL_ONLY"]
            for name, roles in SIGNATURES.items()
        ],
    ]


def expression(predicate, **roles):
    return [
        "Relation",
        "predicate:" + predicate,
        *[
            ["Arg", name, value if value is not None else "UNKNOWN"]
            for name, value in roles.items()
        ],
    ]


def role(expr, name):
    return next(
        (arg[2] for arg in expr[2:] if len(arg) == 3 and arg[:2] == ["Arg", name]), None
    )


class AtomPipeline:
    def __init__(
        self, space, extractor=None, *, mode="hierarchical", feedback=True, encoder=None
    ):
        self.space = space
        self.extractor = extractor or LatticeExtractor()
        self.mode, self.feedback, self.encoder = mode, feedback, encoder

    def completed_stage(self, message_id):
        values = self.space.query(
            ["Stage", message_id, V("stage"), V("hash")], V("stage")
        )
        return max(values, default=-1)

    def _commit(self, message, stage, adds, removes=()):
        adds = sorted({canonical(a): a for a in adds}.values(), key=canonical)
        removes = sorted({canonical(a): a for a in removes}.values(), key=canonical)
        checksum = identity("stage-content", adds, removes)
        adds.append(["Stage", message.message_id, stage, checksum])
        return self.space.apply(
            identity("stage", message.message_id, stage), adds, removes
        )

    def _prior_focus(self, message):
        messages = {
            a[1]: a
            for a in self.space.atoms("Message")
            if a[2] == message.conversation_id and a[1] != message.message_id
        }
        eligible = [
            a
            for a in self.space.atoms("Focus")
            if a[1] == message.conversation_id
            and a[3] in messages
            and a[4] <= message.timestamp
        ]
        if not eligible:
            return []
        latest = max(a[4] for a in eligible)
        return sorted({a[2] for a in eligible if a[4] == latest})[:8]

    def _parse(self, message):
        eligible = {
            a[1]
            for a in self.space.atoms("Concept")
            if a[3] == "EXISTING" or a[4] == message.conversation_id
        }
        aliases = (
            [a[2] for a in self.space.atoms("Alias") if a[1] in eligible][:64]
            if self.feedback
            else []
        )
        return self.extractor.extract(message, self.mode, aliases)

    def _identities(self, message, doc, rows):
        additions, references, uncertain = [], {}, set()
        speaker = identity("speaker", message.conversation_id, message.source_id)
        additions.append(
            ["Referent", speaker, message.conversation_id, message.source_id, "SPEAKER"]
        )
        heads = {r["head"] for r in rows if r["head"] is not None}
        eligible = {
            a[1]
            for a in self.space.atoms("Concept")
            if a[3] == "EXISTING" or a[4] == message.conversation_id
        }
        aliases = (
            [a for a in self.space.atoms("Alias") if a[1] in eligible]
            if self.feedback
            else []
        )
        prior = self.space.atoms("Prior")[:64] if self.feedback else []
        previous = self._prior_focus(message) if self.feedback else []
        subjects = []
        for token in doc:
            if token.i not in heads or token.pos_ not in {"NOUN", "PROPN", "PRON"}:
                continue
            word = token.text.casefold()
            own = occurrence(
                message,
                [[token.idx, token.idx + len(token.text)]],
                [token.pos_],
                token.i,
            )
            additions += occurrence_atoms(own, self.extractor.model)
            if word in SELF:
                ref, status = speaker, "RESOLVED_SPEAKER"
            elif word in PRONOUNS:
                candidates = list(dict.fromkeys(subjects or previous))
                if len(candidates) == 1:
                    ref, status = candidates[0], "CONTEXTUAL_HYPOTHESIS"
                else:
                    ref, status = (
                        identity("referent", message.conversation_id, own["id"]),
                        "UNRESOLVED",
                    )
                    uncertain.add(ref)
                    for candidate in candidates:
                        additions.append(
                            [
                                "Proposal",
                                identity("reference-hypothesis", own["id"], candidate),
                                "REFERS_TO",
                                own["id"],
                                candidate,
                                "UNCALIBRATED",
                            ]
                        )
            else:
                ref, status = (
                    identity("referent", message.conversation_id, own["id"]),
                    "PROVISIONAL",
                )
            references[token.i] = ref
            if status in {"PROVISIONAL", "UNRESOLVED"}:
                additions.append(
                    ["Referent", ref, message.conversation_id, own["id"], status]
                )
            additions.append(["Reference", own["id"], ref, status, message.message_id])
            # A single subject focus avoids merging all nouns by salience or spelling.
            if (
                token.dep_ in {"nsubj", "nsubjpass"}
                and word not in SELF
                and word not in PRONOUNS
            ):
                subjects.append(ref)
            if word not in SELF and word not in PRONOUNS:
                matches = sorted({a[1] for a in aliases if a[2].casefold() == word})
                if not matches:
                    concept = identity(
                        "provisional-concept",
                        message.conversation_id,
                        token.lemma_.casefold(),
                    )
                    additions += [
                        [
                            "Concept",
                            concept,
                            token.lemma_.casefold(),
                            "PROVISIONAL",
                            message.conversation_id,
                        ],
                        ["Alias", concept, token.text],
                    ]
                    matches = [concept]
                    additions.append(
                        [
                            "Indicator",
                            ref,
                            "MISSING_INVENTORY",
                            "YES",
                            message.message_id,
                        ]
                    )
                for concept in matches:
                    score = 1.0
                    for atom in prior:
                        if atom[1] == concept and atom[2].startswith("context-word:"):
                            score += float(
                                atom[2].split(":", 1)[1] in message.content.casefold()
                            )
                    additions.append(
                        [
                            "Hypothesis",
                            identity("type-hypothesis", ref, concept),
                            ref,
                            concept,
                            score,
                            "UNCALIBRATED_SCORE",
                            message.message_id,
                        ]
                    )
                additions.append(
                    [
                        "Hypothesis",
                        identity("type-hypothesis", ref, "UNKNOWN"),
                        ref,
                        "UNKNOWN",
                        1.0,
                        "UNCALIBRATED_SCORE",
                        message.message_id,
                    ]
                )
                additions += [
                    [
                        "Indicator",
                        ref,
                        "AMBIGUITY",
                        "YES" if len(matches) > 1 else "UNKNOWN",
                        message.message_id,
                    ],
                    ["Indicator", ref, "RETRIEVAL_FAILURE", "NO", message.message_id],
                    [
                        "Indicator",
                        ref,
                        "EVIDENCE_SUFFICIENCY",
                        "UNKNOWN",
                        message.message_id,
                    ],
                ]
        focus = subjects[:8] or previous[:8]
        additions += [
            [
                "Focus",
                message.conversation_id,
                ref,
                message.message_id,
                message.timestamp,
            ]
            for ref in focus
        ]
        # Phrase and head occurrences share a referent only through the parser head.
        for row in rows:
            if row["head"] in references:
                additions.append(
                    [
                        "Reference",
                        row["id"],
                        references[row["head"]],
                        "SYNTACTIC_HEAD",
                        message.message_id,
                    ]
                )
        return additions, references, uncertain, speaker

    def _scope(self, message, token, references, speaker):
        ancestors = []
        child = token
        for ancestor in token.ancestors:
            if child.dep_ in {"conj", "parataxis"} and any(
                c.dep_ in {"nsubj", "nsubjpass"} for c in child.children
            ):
                break
            ancestors.append(ancestor)
            child = ancestor
        own_neg = any(c.dep_ == "neg" for c in token.children)
        belief = next(
            (
                a
                for a in ancestors
                if a.lemma_.casefold() in {"think", "believe", "suppose", "doubt"}
            ),
            None,
        )
        report = next(
            (
                a
                for a in ancestors
                if a.lemma_.casefold() in {"say", "report", "claim", "tell"}
            ),
            None,
        )
        polarity = (
            "UNKNOWN" if belief is not None else ("NEGATIVE" if own_neg else "POSITIVE")
        )
        modal = (
            "BELIEF"
            if belief is not None or token.lemma_.casefold() in {"think", "believe"}
            else "ASSERTED"
        )
        if any(
            c.lemma_.casefold() in {"may", "might", "could", "would", "should"}
            for a in [token, *ancestors]
            for c in a.children
        ):
            modal = "POSSIBLE"
        if "?" in token.sent.text:
            modal = "QUESTION"
        attribution = "REPORTED" if report is not None else "DIRECT"
        if report is not None:
            source = next((c for c in report.children if c.dep_ == "nsubj"), None)
            speaker = (
                references.get(source.i, speaker) if source is not None else "UNKNOWN"
            )
        temporal = next(
            (
                w
                for w in ("yesterday", "today", "tomorrow")
                if w in token.sent.text.casefold()
            ),
            "UNKNOWN",
        )
        # Quote-delimited input is preserved as quoted; malformed quotes stay unknown.
        prefix = message.content[: token.idx]
        quotation = "QUOTED" if prefix.count('"') % 2 else "UNQUOTED"
        if message.content.count('"') % 2:
            quotation = "UNKNOWN"
        return speaker, polarity, modal, temporal, attribution, quotation

    def _assertions(self, message, doc, refs, uncertain, speaker):
        adds, removes, claims, event_by_token = [], [], [], {}
        present_occurrences = set(
            self.space.query(
                [
                    "Occurrence",
                    V("id"),
                    message.message_id,
                    V("parts"),
                    V("surface"),
                    V("offset"),
                ],
                V("id"),
            )
        )

        def reference(token):
            return refs.get(token.i) if token is not None else None

        def propose(expr, token, scope=None):
            if len(expr) <= 2:
                return None
            prop = identity("proposition", message.message_id, expr)
            scope = scope or self._scope(message, token, refs, speaker)
            aid = identity("assertion", prop, scope)
            eid = identity("evidence", message.message_id, prop, scope)
            corr = identity(
                "source-observation",
                message.conversation_id,
                message.source_id,
                message.content,
            )
            adds.extend(
                [
                    ["Proposition", prop, message.message_id, expr],
                    ["Assertion", aid, message.message_id, prop, *scope],
                    [
                        "Evidence",
                        eid,
                        message.message_id,
                        identity(
                            "occurrence",
                            message.message_id,
                            [[token.idx, token.idx + len(token.text)]],
                        ),
                    ],
                    [
                        "Support",
                        eid,
                        aid,
                        message.message_id,
                        corr,
                        "PARSED_OBSERVATION",
                    ],
                    ["Active", eid],
                ]
            )
            claims.append((expr, aid, eid, scope))
            return prop

        # Possessives describe an attributed ownership claim, never a world fact.
        for token in doc:
            if token.i in refs and token.pos_ in {"NOUN", "PROPN"}:
                owner = next((c for c in token.children if c.dep_ == "poss"), None)
                if owner is not None:
                    person = (
                        speaker if owner.text.casefold() in SELF else reference(owner)
                    )
                    if person is not None:
                        if token.lemma_.casefold() in {
                            "brother",
                            "sister",
                            "mother",
                            "father",
                            "friend",
                        }:
                            propose(
                                expression(
                                    "kinship",
                                    person=person,
                                    relative=refs[token.i],
                                    kind=token.lemma_,
                                ),
                                token,
                            )
                        elif token.lemma_.casefold() in {
                            "jaguar",
                            "car",
                            "vehicle",
                            "truck",
                            "bicycle",
                            "house",
                        }:
                            propose(
                                expression(
                                    "owns", owner=person, possessed=refs[token.i]
                                ),
                                token,
                            )
                        else:
                            propose(
                                expression(
                                    "possessive", associated=person, head=refs[token.i]
                                ),
                                token,
                            )
        for token in doc:
            if token.pos_ != "VERB":
                continue
            if (
                identity(
                    "occurrence",
                    message.message_id,
                    [[token.idx, token.idx + len(token.text)]],
                )
                not in present_occurrences
            ):
                continue
            lemma = token.lemma_.casefold()
            subject = next(
                (c for c in token.children if c.dep_ in {"nsubj", "nsubjpass"}), None
            )
            if subject is None:
                subject = next(
                    (
                        c
                        for a in token.ancestors
                        for c in a.children
                        if c.dep_ == "nsubj"
                    ),
                    None,
                )
            if (
                subject is None
                and token.dep_ in {"acl", "relcl"}
                and token.head.pos_ in {"NOUN", "PROPN"}
            ):
                subject = token.head
            obj = next(
                (c for c in token.children if c.dep_ in {"dobj", "obj", "attr"}), None
            )
            preps = {
                c.lemma_.casefold(): next(
                    (p for p in c.children if p.dep_ == "pobj"), None
                )
                for c in token.children
                if c.dep_ in {"prep", "agent"}
            }
            if lemma in {"belong", "own", "possess"}:
                possessed, owner = (
                    (reference(subject), reference(preps.get("to")))
                    if lemma == "belong"
                    else (reference(obj), reference(subject))
                )
                if (
                    subject is not None
                    and subject.dep_ == "nsubjpass"
                    and lemma in {"own", "possess"}
                ):
                    possessed, owner = reference(subject), reference(preps.get("by"))
                if owner or possessed:
                    propose(expression("owns", owner=owner, possessed=possessed), token)
                continue
            kind = (
                "visit"
                if lemma in {"take", "go", "drive", "bring"} and "to" in preps
                else lemma
            )
            event = identity("event", message.message_id, token.idx)
            event_by_token[token.i] = event
            adds.append(["Event", event, message.message_id, "predicate:" + kind])
            if kind not in SIGNATURES:
                adds.append(
                    [
                        "Predicate",
                        "predicate:" + kind,
                        1,
                        ["Roles", "event", "agent", "patient"],
                        "PROVISIONAL_CONTEXTUAL",
                    ]
                )
            args = dict(event=event)
            if kind in {"overheat", "leak"}:
                args["participant"] = reference(subject)
            elif kind == "visit":
                args.update(
                    agent=reference(subject),
                    participant=reference(obj),
                    destination=reference(preps.get("to")),
                )
            elif kind in {"say", "think", "disagree"}:
                args["speaker" if kind != "think" else "thinker"] = reference(subject)
                # Nested proposition references are completed below after all predicates exist.
            else:
                if subject is not None and subject.dep_ == "nsubjpass":
                    args.update(
                        agent=reference(preps.get("by")), patient=reference(subject)
                    )
                else:
                    args.update(agent=reference(subject), patient=reference(obj))
            propose(expression(kind, **args), token)
        # Preserve clausal embedding as explicit content links to propositions.
        by_event = {
            role(expr, "event"): identity("proposition", message.message_id, expr)
            for expr, _, _, _ in claims
            if role(expr, "event")
        }
        for token in doc:
            if (
                token.i in event_by_token
                and token.head.i in event_by_token
                and token.dep_ in {"ccomp", "xcomp"}
            ):
                parent = token.head
                nested = by_event.get(event_by_token[token.i])
                if parent.lemma_.casefold() in {"say", "think", "believe", "claim"}:
                    propose(
                        expression(
                            parent.lemma_.casefold(),
                            event=event_by_token[parent.i],
                            content=nested,
                        ),
                        parent,
                    )
            if token.lemma_.casefold() == "disagree" and token.i in event_by_token:
                reported = [
                    (expr, scope)
                    for expr, _, _, scope in claims
                    if scope[4] == "REPORTED"
                ]
                if len(reported) == 1:
                    expr, _ = reported[0]
                    source = next(
                        (c for c in token.children if c.dep_ == "nsubj"), None
                    )
                    propose(
                        expression(
                            "disagree",
                            event=event_by_token[token.i],
                            speaker=reference(source),
                            content=identity("proposition", message.message_id, expr),
                        ),
                        token,
                    )
        # A correction removes only supported ownership assertions by the same speaker.
        correction = bool(
            re.search(r"\b(actually|correction|instead)\b", message.content, re.I)
        )
        prior_messages = {
            a[1]: a
            for a in self.space.atoms("Message")
            if a[2] == message.conversation_id
        }
        for expr, aid, eid, scope in claims:
            if (
                not correction
                or expr[1] != "predicate:owns"
                or role(expr, "possessed") in uncertain
                or role(expr, "possessed") == "UNKNOWN"
                or role(expr, "owner") == "UNKNOWN"
                or scope[1:3] != ("POSITIVE", "ASSERTED")
                or scope[4:] != ("DIRECT", "UNQUOTED")
            ):
                continue
            for old in self.current_claims(message.conversation_id):
                old_expr, old_assertion, old_evidence = (
                    old["expression"],
                    old["assertion"],
                    old["evidence"],
                )
                if (
                    old_expr[1] == "predicate:owns"
                    and role(old_expr, "possessed") == role(expr, "possessed")
                    and old_assertion[4] == scope[0]
                    and old_assertion[2] != message.message_id
                ):
                    if prior_messages[old_assertion[2]][4] > message.timestamp:
                        removes.append(["Active", eid])
                        adds.append(
                            [
                                "Indicator",
                                aid,
                                "OUT_OF_ORDER",
                                "YES",
                                message.message_id,
                            ]
                        )
                    else:
                        removes.append(["Active", old_evidence])
                        adds.append(
                            ["Supersedes", aid, old_assertion[1], message.message_id]
                        )
                        removes += self.dependent_removals(old_evidence)
        return adds, removes

    def current_claims(self, conversation):
        pattern = [
            ",",
            [
                "Message",
                V("m"),
                conversation,
                V("source"),
                V("time"),
                V("text"),
                V("seq"),
            ],
            ["Proposition", V("p"), V("m"), V("expression")],
            [
                "Assertion",
                V("a"),
                V("m"),
                V("p"),
                V("speaker"),
                V("polarity"),
                V("modality"),
                V("temporal"),
                V("attribution"),
                V("quote"),
            ],
            ["Support", V("e"), V("a"), V("m"), V("corr"), V("kind")],
            ["Active", V("e")],
        ]
        template = [
            V("expression"),
            [
                "Assertion",
                V("a"),
                V("m"),
                V("p"),
                V("speaker"),
                V("polarity"),
                V("modality"),
                V("temporal"),
                V("attribution"),
                V("quote"),
            ],
            V("e"),
        ]
        return [
            dict(expression=e, assertion=a, evidence=s)
            for e, a, s in self.space.query(pattern, template)
        ]

    def contextual_paths(self, conversation):
        """Native three-relation join: claimed owner of an overheated, garage-visited referent."""
        pattern = [","]
        expressions = [
            expression("owns", owner=V("owner"), possessed=V("referent")),
            expression("overheat", event=V("overheat"), participant=V("referent")),
            expression(
                "visit",
                event=V("visit"),
                agent=V("agent"),
                participant=V("referent"),
                destination=V("destination"),
            ),
        ]
        for i, expr in enumerate(expressions):
            mid, prop, aid, eid = [
                V(str(i) + suffix) for suffix in ("m", "p", "a", "e")
            ]
            pattern += [
                [
                    "Message",
                    mid,
                    conversation,
                    V(str(i) + "source"),
                    V(str(i) + "time"),
                    V(str(i) + "text"),
                    V(str(i) + "seq"),
                ],
                ["Proposition", prop, mid, expr],
                [
                    "Assertion",
                    aid,
                    mid,
                    prop,
                    V(str(i) + "speaker"),
                    "POSITIVE",
                    "ASSERTED",
                    V(str(i) + "temporal"),
                    "DIRECT",
                    "UNQUOTED",
                ],
                [
                    "Support",
                    eid,
                    aid,
                    mid,
                    V(str(i) + "correlation"),
                    V(str(i) + "kind"),
                ],
                ["Active", eid],
            ]
        return self.space.query(
            pattern,
            [V("owner"), V("referent"), V("overheat"), V("visit"), V("destination")],
        )

    def dependent_removals(self, evidence):
        result = []
        dependencies = self.space.atoms("DependsOn")
        derived = {a[1]: a for a in self.space.atoms("Derived")}
        supported = {a[1] for a in self.space.atoms("Support")}
        bindings16 = {
            a[1]
            for a in self.space.atoms("Proposal")
            if a[2]
            in {
                "CONTEXTUAL_BINDING_V16",
                "CONTEXTUAL_BINDING_V17",
                "CONTEXTUAL_JUSTIFICATION_V17",
                "CONTEXTUAL_CAPACITY_V17",
                "REFERENCE_PROJECTION_V19",
                "REFERENCE_EPOCH_V19",
            }
        }
        pending, seen = [evidence], set()
        while pending and len(seen) < 256:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            for atom in dependencies:
                if atom[2] == current:
                    result.append(atom)
                    if atom[1] in derived:
                        result.append(derived[atom[1]])
                    if atom[1] in supported or atom[1] in bindings16:
                        result.append(["Active", atom[1]])
                    pending.append(atom[1])
        if pending:
            raise ValueError("Dependency fanout exceeds admitted update bound")
        return result

    def withdraw(self, message_id):
        evidence = self.space.query(
            [",", ["Evidence", V("e"), message_id, V("o")], ["Active", V("e")]], V("e")
        )
        removes = []
        if self.space.query(
            ["Proposal", V("p"), "EVENT_ROLE_CONTRACT_V16", message_id, V("v"), V("s")],
            limit=1,
        ):
            versions = self.space.query(
                [
                    ",",
                    [
                        "Proposal",
                        V("v"),
                        "EVIDENCE_VERSION",
                        message_id,
                        V("source"),
                        "ACTIVE_INPUT",
                    ],
                    ["Active", V("v")],
                ],
                V("v"),
            )
            for version in versions:
                removes.extend([["Active", version], *self.dependent_removals(version)])
        if not evidence and not removes:
            return dict(replayed=True)
        for item in evidence:
            removes.append(["Active", item])
            removes += self.dependent_removals(item)
        removes += [a for a in self.space.atoms("Focus") if a[3] == message_id]
        return self.space.apply(
            identity("withdraw", message_id),
            [],
            sorted({canonical(a): a for a in removes}.values(), key=canonical),
        )

    def run(self, message, budget, max_stage=4):
        old = self.space.query(
            ["Message", message.message_id, V("c"), V("s"), V("t"), V("x"), V("q")]
        )
        if old and old[0][1:6] != [
            message.message_id,
            message.conversation_id,
            message.source_id,
            message.timestamp,
            message.content,
        ]:
            raise ValueError("Message identity is immutable")
        receipts = []
        for stage in range(
            self.completed_stage(message.message_id) + 1, min(4, max_stage) + 1
        ):
            budget.reserve()
            started = time.perf_counter()
            adds, removes = [], []
            detail = {}
            if stage == 0:
                prior = self.space.atoms("Message")
                adds.append(
                    [
                        "Message",
                        message.message_id,
                        message.conversation_id,
                        message.source_id,
                        message.timestamp,
                        message.content,
                        len(prior),
                    ]
                )
                for row in self.extractor.cheap(message):
                    adds += occurrence_atoms(row, "unicode-token-v1")
            elif stage in {1, 2}:
                doc, rows, nesting, detail = self._parse(message)
                for row in rows:
                    adds += occurrence_atoms(row, self.extractor.model)
                adds += nesting
                identities, refs, uncertain, speaker = self._identities(
                    message, doc, rows
                )
                adds += identities
                if stage == 2:
                    claims, removes = self._assertions(
                        message, doc, refs, uncertain, speaker
                    )
                    adds += claims
            elif stage == 3:
                doc, rows, _, detail = self._parse(message)
                if self.encoder is not None:
                    views, detail = self.encoder.attach(message, rows, budget)
                    adds += views
                    if self.feedback:
                        from .atom_views import retrieve_candidates

                        hypotheses, retrieval = retrieve_candidates(
                            self.space,
                            message,
                            views,
                            self.encoder.contracts["mean-prefix"].identity,
                            budget,
                        )
                        adds += hypotheses
                        detail["native_retrieval"] = retrieval
                else:
                    detail["encoding"] = "NOT_CONFIGURED"
                if self.feedback:
                    # Expansion is read from the native space, bounded to two links and 16 results.
                    prior = [
                        c
                        for c in self.current_claims(message.conversation_id)
                        if c["assertion"][2] != message.message_id
                    ][:16]
                    for claim in prior:
                        adds.append(
                            [
                                "Proposal",
                                identity(
                                    "neighborhood",
                                    message.message_id,
                                    claim["assertion"][1],
                                ),
                                "PRIOR_CONTEXT",
                                message.message_id,
                                claim["assertion"][1],
                                "NOT_INDEPENDENT_EVIDENCE",
                            ]
                        )
                    detail["feedback"] = dict(
                        prior_claims=len(prior),
                        depth=2,
                        fanout=16,
                        derived_support_reused=False,
                    )
                adds.append(
                    [
                        "Episode",
                        message.message_id,
                        message.conversation_id,
                        "CONTEXTUAL_UNTRUSTED",
                    ]
                )
            else:
                for event in self.space.query(
                    ["Event", V("e"), message.message_id, "predicate:overheat"], V("e")
                )[:8]:
                    budget.check()
                    answer = self.space.pln(message.conversation_id, event)
                    detail[event] = answer
                    if answer["premises"] and answer["confidence"] > 0:
                        identifier = identity(
                            "derived", message.conversation_id, event, answer["stamps"]
                        )
                        adds.append(
                            [
                                "Derived",
                                identifier,
                                message.conversation_id,
                                ["ScopedInspection", event],
                                answer["strength"],
                                answer["confidence"],
                                answer["stamps"],
                            ]
                        )
                        for claim in self.current_claims(message.conversation_id):
                            if role(claim["expression"], "event") == event:
                                adds.append(
                                    ["DependsOn", identifier, claim["evidence"]]
                                )
            budget.check()
            commit = self._commit(message, stage, adds, removes)
            receipts.append(
                dict(
                    stage=stage,
                    seconds=time.perf_counter() - started,
                    commit=commit,
                    proposed_atoms=len(adds),
                    withdrawals=len(removes),
                    detail=detail,
                )
            )
        return receipts
