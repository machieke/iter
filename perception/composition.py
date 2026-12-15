"""Versioned opt-in event composition; semantic state is read from native PeTTa."""

from __future__ import annotations

import re
from collections import defaultdict

from .atom_lattice import LatticeExtractor, occurrence, occurrence_atoms
from .atom_pipeline import AtomPipeline, PRONOUNS, SELF, role
from .atomspace import canonical, identity, variable as V
from .contextual import ContextPipeline, RankedLattice

CONTRACT = "composition-v1"
NOMINAL = {
    "repair": "repair",
    "inspection": "inspect",
    "destruction": "destroy",
    "failure": "fail",
    "ownership": "owns",
    "overheating": "overheat",
}
EQUIVALENTS = {
    "fix": "repair",
    "mend": "repair",
    "own": "owns",
    "possess": "owns",
    "belong": "owns",
}
KNOWN = {
    "repair",
    "inspect",
    "destroy",
    "fail",
    "owns",
    "overheat",
    "leak",
    "visit",
    "say",
    "think",
    "deny",
    "claim",
    "kinship",
    "part_of",
    "possessive",
    "state",
}
ENTITY_KINDS = {"ENTITY", "NOUN_PHRASE", "PROPN", "NOUN", "PRON", "ARGUMENT_HEAD"}


def components(tokens):
    """Coalesce adjacent token intervals; retain genuinely discontinuous pieces."""
    result = []
    for token in sorted({t.i: t for t in tokens}.values(), key=lambda t: t.idx):
        a, b = token.idx, token.idx + len(token.text)
        if result and a <= result[-1][1] + 1:
            result[-1][1] = b
        else:
            result.append([a, b])
    return result


def event_frames(doc, limit=32):
    """Evidence-bearing triggers and n-ary roles; missing arguments stay missing."""
    frames = []

    def child(t, deps):
        return next((c for c in t.children if c.dep_ in deps), None)

    def expanded(t):
        return [t, *list(t.conjuncts)[:3]] if t is not None else []

    def add(t, kind, arguments, form, trigger_tokens=None, extra=None):
        args = [(name, x.i) for name, value in arguments for x in expanded(value)]
        frames.append(
            dict(
                trigger=t.i,
                kind=kind,
                roles=args,
                form=form,
                trigger_parts=components(trigger_tokens or [t]),
                extra=extra or {},
            )
        )

    for t in doc:
        lemma = t.lemma_.casefold()
        preps = {
            c.lower_: child(c, {"pobj", "obj"})
            for c in t.children
            if c.dep_ in {"prep", "agent"}
        }
        subject = child(t, {"nsubj", "nsubjpass", "csubj"})
        # Conjunct ellipsis is represented explicitly; do not assume xcomp control.
        inherited = False
        if subject is None and t.dep_ == "conj" and t.head.pos_ == "VERB":
            subject = child(t.head, {"nsubj", "nsubjpass"})
            inherited = subject is not None
        obj = child(t, {"dobj", "obj", "attr"})
        passive = subject is not None and subject.dep_ == "nsubjpass"
        if t.pos_ == "VERB":
            kind = EQUIVALENTS.get(lemma, lemma)
            particles = [c for c in t.children if c.dep_ == "prt"]
            if particles:
                kind += "_" + "_".join(c.lemma_.casefold() for c in particles)
            if lemma in {"take", "go", "drive", "bring"} and "to" in preps:
                kind = "visit"
            if kind == "owns":
                args = (
                    [("owner", preps.get("to")), ("possessed", subject)]
                    if lemma == "belong"
                    else [
                        ("owner", preps.get("by") if passive else subject),
                        ("possessed", subject if passive else obj),
                    ]
                )
            elif kind in {"overheat", "leak"}:
                args = [("participant", subject)]
            elif kind == "visit":
                args = [
                    ("agent", subject),
                    ("participant", obj),
                    ("destination", preps.get("to")),
                ]
            else:
                args = [
                    ("agent", preps.get("by") if passive else subject),
                    ("patient", subject if passive else obj),
                ]
            if kind not in {"owns", "visit"}:
                args += [
                    ("recipient", child(t, {"dative"})),
                    ("location", preps.get("in") or preps.get("at")),
                ]
            add(
                t,
                kind,
                args,
                "PASSIVE" if passive else "VERBAL",
                [t, *particles],
                dict(inherited_conj_subject=inherited),
            )
        elif t.pos_ == "AUX" and lemma == "be":
            value = child(t, {"acomp", "attr"})
            if value is not None:
                add(t, "state", [("participant", subject), ("value", value)], "COPULAR")
        elif t.pos_ == "ADJ" and (
            subject is not None or any(c.dep_ == "cop" for c in t.children)
        ):
            add(t, "state", [("participant", subject), ("value", t)], "ADJECTIVAL")
        elif t.pos_ == "NOUN" and lemma in NOMINAL:
            add(
                t,
                NOMINAL[lemma],
                [("agent", preps.get("by")), ("patient", preps.get("of"))],
                "NOMINAL",
            )
        if t.pos_ in {"NOUN", "PROPN"}:
            poss = child(t, {"poss"})
            if poss is not None:
                if lemma in {"brother", "sister", "mother", "father", "friend"}:
                    add(
                        t,
                        "kinship",
                        [("person", poss), ("relative", t)],
                        "POSSESSIVE",
                        extra=dict(kind=lemma),
                    )
                elif lemma in {"system", "engine", "wheel", "component", "part"}:
                    add(t, "part_of", [("part", t), ("whole", poss)], "POSSESSIVE")
                else:
                    kind = (
                        "owns"
                        if lemma
                        in {"jaguar", "car", "vehicle", "truck", "bicycle", "house"}
                        else "possessive"
                    )
                    names = (
                        ("owner", "possessed")
                        if kind == "owns"
                        else ("associated", "head")
                    )
                    add(t, kind, [(names[0], poss), (names[1], t)], "POSSESSIVE")
    frames.sort(key=lambda f: (doc[f["trigger"]].idx, f["kind"]))
    for f in frames:
        t = doc[f["trigger"]]
        f["embedded_in"] = (
            t.head.i if t.dep_ in {"ccomp", "xcomp"} and t.head.i != t.i else None
        )
    return frames[:limit], dict(
        generated=len(frames), retained=min(limit, len(frames)), limit=limit
    )


class RoleLattice(RankedLattice):
    def __init__(self, selection="role", budget=64):
        super().__init__("ranked" if selection == "role" else selection, budget)
        self.selection = selection
        self._cached = None

    def parse(self, message):
        key = (message.message_id, message.content)
        if self._cached is None or self._cached[0] != key:
            self._cached = (key, LatticeExtractor.parse(self, message))
        return self._cached[1]

    def cheap(self, message):
        # Cheap lexical atoms are reported separately from semantic proposals.
        return super().cheap(message)[: self.budget]

    def extract(self, message, mode="hierarchical", aliases=()):
        if self.selection != "role":
            return super().extract(message, mode, aliases)
        doc, rows, _, detail = LatticeExtractor.extract(
            self, message, "hierarchical", aliases
        )
        frames, counts = event_frames(doc)
        by_id = {r["id"]: r for r in rows}
        for frame in frames:
            trigger = occurrence(
                message, frame["trigger_parts"], ["PREDICATE_TRIGGER"], frame["trigger"]
            )
            old = by_id.setdefault(trigger["id"], trigger)
            old["kinds"] = sorted(set(old["kinds"] + trigger["kinds"]))
            for _, index in frame["roles"]:
                t = doc[index]
                head = occurrence(
                    message,
                    [[t.idx, t.idx + len(t.text)]],
                    ["ARGUMENT_HEAD", t.pos_],
                    t.i,
                )
                old = by_id.setdefault(head["id"], head)
                old["kinds"] = sorted(set(old["kinds"] + head["kinds"]))

        def rank(r):
            return (
                0
                if "PREDICATE_TRIGGER" in r["kinds"]
                else 1
                if "ARGUMENT_HEAD" in r["kinds"]
                else 2
                if set(r["kinds"]) & {"ENTITY", "NOUN_PHRASE"}
                else 3,
                r["components"],
            )

        selected = sorted(
            sorted(by_id.values(), key=rank)[: self.budget],
            key=lambda r: r["components"],
        )
        for r in selected:
            if r["head"] is not None:
                r["head_offset"] = doc[r["head"]].idx
                r["dependency"] = doc[r["head"]].dep_
        edges = []
        for a in selected:
            for b in selected:
                if a["id"] != b["id"] and all(
                    any(x <= u and v <= y for x, y in a["components"])
                    for u, v in b["components"]
                ):
                    edges.append(["Contains", a["id"], b["id"]])
        detail.update(
            selection="role",
            budget=self.budget,
            proposed=len(by_id),
            retained=len(selected),
            omitted=len(by_id) - len(selected),
            frames=counts,
            argument_heads_charged=True,
        )
        return doc, selected, edges, detail


def mention_key(token):
    return " ".join(
        t.lemma_.casefold()
        for t in sorted(
            [token, *[c for c in token.children if c.dep_ == "compound"]],
            key=lambda t: t.i,
        )
    )


class CompositionalPipeline(ContextPipeline):
    def __init__(
        self,
        space,
        extractor=None,
        *,
        selection="role",
        span_budget=64,
        identity_policy="strict",
        roles=True,
        **kwargs,
    ):
        if identity_policy not in {"none", "lexical", "strict", "balanced"}:
            raise ValueError("Unknown identity policy")
        super().__init__(
            space, extractor or RoleLattice(selection, span_budget), **kwargs
        )
        self.identity_policy = identity_policy
        self.roles_enabled = roles

    def completed_stage(self, message_id):
        stage = super().completed_stage(message_id)
        if stage >= 0 and not self.space.query(
            ["Proposal", V("id"), "ATOM_CONTRACT", message_id, CONTRACT, V("status")],
            limit=1,
        ):
            raise ValueError(
                "Existing message has incompatible pre-composition stages; explicit new ingest required"
            )
        return stage

    def _commit(self, message, stage, adds, removes=()):
        if stage == 0:
            adds = [
                *adds,
                [
                    "Proposal",
                    identity("contract", message.message_id, CONTRACT),
                    "ATOM_CONTRACT",
                    message.message_id,
                    CONTRACT,
                    "OPT_IN",
                ],
            ]
        return super()._commit(message, stage, adds, removes)

    def _identities(self, message, doc, rows):
        adds = []
        refs = {}
        uncertain = set()
        speaker = identity("speaker", message.conversation_id, message.source_id)
        adds.append(
            ["Referent", speaker, message.conversation_id, message.source_id, "SPEAKER"]
        )
        heads = {
            r["head"]
            for r in rows
            if r["head"] is not None and set(r["kinds"]) & ENTITY_KINDS
        }
        # An argument head must already fit in the semantic proposal budget.
        exact = {tuple(r["components"][0]) for r in rows if len(r["components"]) == 1}
        heads = {
            i for i in heads if (doc[i].idx, doc[i].idx + len(doc[i].text)) in exact
        }
        messages = {
            a[1]: a
            for a in self.space.atoms("Message")
            if a[2] == message.conversation_id
        }
        active_messages = {
            s[3]
            for s in self.space.atoms("Support")
            if ["Active", s[1]] in self.space.atoms("Active")
        }
        prior = []
        if self.feedback and not message.source_id.endswith(":unspecified"):
            for p in self.space.atoms("Proposal"):
                if p[2] != "MENTION_V1":
                    continue
                meta = p[4]
                old = messages.get(meta[0])
                if (
                    old
                    and old[1] != message.message_id
                    and old[3] == message.source_id
                    and old[4] <= message.timestamp
                    and old[1] in active_messages
                ):
                    prior.append(meta)
        candidates = prior[-32:]
        focus = []
        concepts = {a[1]: a for a in self.space.atoms("Concept")}
        aliases = (
            [
                a
                for a in self.space.atoms("Alias")
                if a[1] in concepts
                and (
                    concepts[a[1]][3] == "EXISTING"
                    or concepts[a[1]][4] == message.conversation_id
                )
            ]
            if self.feedback
            else []
        )
        for i in sorted(heads):
            t = doc[i]
            word = t.lower_
            own = occurrence(message, [[t.idx, t.idx + len(t.text)]], [t.pos_], i)
            ownref = identity("referent", message.conversation_id, own["id"])
            ref = ownref
            number = "Plural" if "Plur" in t.morph.get("Number") else "Sing"
            label = mention_key(t)
            etype = t.ent_type_ or "UNKNOWN"
            status = "NEW_OR_NIL"
            adds.append(
                ["Referent", ownref, message.conversation_id, own["id"], "PROVISIONAL"]
            )
            scope = self._scope(message, t, refs, speaker)
            temporal = scope[3]
            alternatives = []
            distractor = bool(
                re.search(r"\b(another|different|other)\b", t.sent.text, re.I)
            )
            for old in candidates[-32:]:
                # [message, occurrence, own-ref, label, type, number, role, sentence, time, link-state]
                if old[2] == ownref or old[5] != number or old[9] != "NEW_OR_NIL":
                    continue
                if etype != "UNKNOWN" and old[4] != "UNKNOWN" and etype != old[4]:
                    continue
                if temporal != "UNKNOWN" and old[8] != "UNKNOWN" and temporal != old[8]:
                    continue
                named = word not in SELF | PRONOUNS and label == old[3]
                pronominal = word in PRONOUNS and (
                    (word in {"he", "him", "his", "she", "her"} and old[4] == "PERSON")
                    or (word in {"it", "its"} and old[4] != "PERSON")
                    or word in {"they", "them", "their"}
                )
                if old[4] in {
                    "DATE",
                    "TIME",
                    "CARDINAL",
                    "ORDINAL",
                    "QUANTITY",
                    "PERCENT",
                    "MONEY",
                }:
                    pronominal = False
                if (
                    pronominal
                    and old[0] != message.message_id
                    and old[2] not in self._prior_focus(message)
                ):
                    continue
                if named or pronominal:
                    alternatives.append(old)
            unique = {a[2]: a for a in alternatives}
            selected = None
            if word in SELF:
                ref = speaker
                status = "EXPLICIT_SPEAKER"
            elif (
                self.identity_policy != "none"
                and self.coreference
                and not distractor
                and scope[4:] == ("DIRECT", "UNQUOTED")
            ):
                if self.identity_policy == "lexical" and alternatives:
                    selected = alternatives[-1]
                elif len(unique) == 1:
                    candidate = next(iter(unique.values()))
                    repeated_name = (
                        word not in PRONOUNS
                        and (
                            etype != "UNKNOWN"
                            or self.identity_policy == "balanced"
                            or bool(
                                re.search(
                                    r"\b(actually|correction|instead)\b",
                                    message.content,
                                    re.I,
                                )
                            )
                        )
                        and (
                            candidate[0] != message.message_id
                            or candidate[7] != t.sent.start
                        )
                    )
                    # Pronoun linking requires one compatible unlinked antecedent.
                    if repeated_name or word in PRONOUNS:
                        selected = candidate
                if selected is not None:
                    ref = selected[2]
                    status = "REVERSIBLE_IDENTITY_HYPOTHESIS"
            if word in PRONOUNS and selected is None:
                uncertain.add(ref)
                status = "UNRESOLVED"
            refs[i] = ref
            for old in alternatives:
                adds.append(
                    [
                        "Proposal",
                        identity(
                            "identity-candidate-v1",
                            message.message_id,
                            own["id"],
                            old[2],
                        ),
                        "IDENTITY_CANDIDATE",
                        own["id"],
                        [old[2], 1.0, "TYPE_NUMBER_TIME_CONTEXT"],
                        "TENTATIVE_NOT_SUPPORT",
                    ]
                )
            adds.append(
                [
                    "Proposal",
                    identity("identity-nil-v1", own["id"]),
                    "IDENTITY_CANDIDATE",
                    own["id"],
                    ["NIL", 0.0, "NO_CALIBRATED_POSTERIOR"],
                    "ALTERNATIVE",
                ]
            )
            adds.append(["Reference", own["id"], ref, status, message.message_id])
            meta = [
                message.message_id,
                own["id"],
                ownref,
                label,
                etype,
                number,
                t.dep_,
                t.sent.start,
                temporal,
                status,
            ]
            adds.append(
                [
                    "Proposal",
                    identity("mention-v1", own["id"]),
                    "MENTION_V1",
                    own["id"],
                    meta,
                    "OBSERVED_PARSE",
                ]
            )
            candidates.append(meta)
            if t.dep_ in {"nsubj", "nsubjpass"} and word not in SELF | PRONOUNS:
                focus.append(ref)
            if word not in SELF | PRONOUNS:
                matches = sorted(
                    {a[1] for a in aliases if a[2].casefold() in {word, label}}
                )
                if not matches and self.discovery != "none":
                    signature = (
                        [etype, t.head.text.casefold(), t.dep_]
                        if self.discovery == "contextual"
                        else []
                    )
                    cid = identity(
                        "concept-v3",
                        message.conversation_id,
                        label,
                        signature,
                        own["id"] if self.discovery == "always" else "",
                    )
                    adds.extend(
                        [
                            [
                                "Concept",
                                cid,
                                label,
                                "PROVISIONAL",
                                message.conversation_id,
                            ],
                            ["Alias", cid, t.text],
                            [
                                "Proposal",
                                identity("concept-occ-v3", message.message_id, cid),
                                "CONCEPT_OCCURRENCE",
                                cid,
                                message.message_id,
                                "REUSED" if cid in concepts else "PROPOSED",
                            ],
                        ]
                    )
                    matches = [cid]
                for cid in [*matches, "UNKNOWN"]:
                    cue = 0
                    if cid == "concept:vehicle":
                        cue = int(
                            any(
                                w in message.content.casefold()
                                for w in ("garage", "cooling", "repair", "mechanic")
                            )
                        )
                    if cid == "concept:animal":
                        cue = int(
                            any(
                                w in message.content.casefold()
                                for w in ("prey", "forest", "stalk", "wild")
                            )
                        )
                    adds.append(
                        [
                            "Hypothesis",
                            identity("type-v3", message.message_id, own["id"], cid),
                            ref,
                            cid,
                            1.0 + cue,
                            "UNCALIBRATED_SCORE",
                            message.message_id,
                        ]
                    )
        for row in rows:
            if row["head"] in refs and set(row["kinds"]) & ENTITY_KINDS:
                adds.append(
                    [
                        "Reference",
                        row["id"],
                        refs[row["head"]],
                        "SYNTACTIC_HEAD",
                        message.message_id,
                    ]
                )
        adds.extend(
            ["Focus", message.conversation_id, r, message.message_id, message.timestamp]
            for r in sorted(set(focus))[:8]
        )
        return adds, refs, uncertain, speaker

    def _assertions(self, message, doc, refs, uncertain, speaker):
        frames, _ = self._event_frames(doc)
        # Lexical stage-zero tokens are not an excuse to bypass semantic selection.
        _, selected, _, _ = self._parse(message)
        allowed = {r["id"] for r in selected}
        frames = [
            f
            for f in frames
            if occurrence(message, f["trigger_parts"])["id"] in allowed
        ]
        adds = []
        removes = []
        built = {}
        claims = []

        def build(frame, stack=()):
            key = (frame["trigger"], frame["kind"])
            if key in built:
                return built[key]
            if key in stack or len(stack) > 16:
                raise ValueError("Cyclic or over-deep event composition")
            t = doc[frame["trigger"]]
            kind = frame["kind"]
            occ = occurrence(message, frame["trigger_parts"])
            signature = sorted({name for name, _ in frame["roles"]})
            if kind in KNOWN:
                predicate = "predicate:" + kind
            elif self.discovery == "none":
                predicate = "predicate:UNKNOWN"
            else:
                predicate = "predicate:" + identity(
                    "scoped-event-type",
                    message.conversation_id,
                    kind,
                    signature,
                    occ["id"] if self.discovery == "always" else "",
                )
            event = identity("event-v1", message.message_id, occ["id"], kind)
            contract16 = None
            if getattr(self, "contracts16", None):
                from .role_contracts import frame_contract, native_contract

                contract16 = frame_contract(doc, frame)
                adds.append(
                    native_contract(
                        message,
                        event,
                        contract16,
                        self.profile["id"],
                        self.version(message.message_id),
                    )
                )
            arguments = defaultdict(list)
            for name, index in frame["roles"]:
                if contract16:
                    name = contract16["mapping"].get(name, name)
                arguments[name].append(refs.get(index, "UNKNOWN"))
            for required in (
                contract16["required"]
                if contract16
                else {"owner", "possessed"}
                if kind == "owns"
                else {"participant"}
                if kind in {"overheat", "leak"}
                else {"agent", "participant", "destination"}
                if kind == "visit"
                else {"agent", "patient"}
                if frame["form"] in {"VERBAL", "PASSIVE", "NOMINAL"}
                else set()
            ):
                arguments.setdefault(required, ["UNKNOWN"])
            for nested in frames:
                if (
                    nested["embedded_in"] == frame["trigger"]
                    and nested is not frame
                    and (
                        kind
                        in {
                            "say",
                            "think",
                            "deny",
                            "claim",
                            "believe",
                            "promise",
                            "want",
                            "ask",
                            "plan",
                        }
                        or (nested["trigger"] > frame["trigger"] and kind != "visit")
                    )
                ):
                    arguments["content"].append(build(nested, (*stack, key)))
            if "kind" in frame["extra"]:
                arguments["kind"] = [frame["extra"]["kind"]]
            if not self.roles_enabled:
                arguments = {
                    "argument": list(
                        dict.fromkeys(
                            x for values in arguments.values() for x in values
                        )
                    )
                }
            expr = ["Relation", predicate, ["Arg", "event", event]]
            for name, values in sorted(arguments.items()):
                values = list(dict.fromkeys(values))
                expr.append(
                    [
                        "Arg",
                        name,
                        values[0] if len(values) == 1 else ["Participants", *values],
                    ]
                )
            scope = self._scope(message, t, refs, speaker)
            # A denial's embedded proposition stays attributed negative evidence.
            denier = next(
                (a for a in t.ancestors if a.lemma_.casefold() == "deny"), None
            )
            if denier is not None:
                s = next((c for c in denier.children if c.dep_ == "nsubj"), None)
                scope = (
                    refs.get(s.i, "UNKNOWN") if s is not None else "UNKNOWN",
                    "NEGATIVE",
                    scope[2],
                    scope[3],
                    "REPORTED",
                    scope[5],
                )
            prop = identity("proposition", message.message_id, expr)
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
                    [
                        "Predicate",
                        predicate,
                        1,
                        ["Roles", "event", *sorted(arguments)],
                        "COMPOSITION_CONTEXTUAL"
                        if kind in KNOWN
                        else "PROVISIONAL_CONTEXTUAL",
                    ],
                    ["Event", event, message.message_id, predicate],
                    ["Proposition", prop, message.message_id, expr],
                    ["Assertion", aid, message.message_id, prop, *scope],
                    ["Evidence", eid, message.message_id, occ["id"]],
                    [
                        "Support",
                        eid,
                        aid,
                        message.message_id,
                        corr,
                        "COMPOSITION_OBSERVATION",
                    ],
                    ["Active", eid],
                    [
                        "Proposal",
                        identity("frame-v1", event),
                        "EVENT_FRAME",
                        message.message_id,
                        [
                            event,
                            occ["id"],
                            kind,
                            frame["form"],
                            [[name, index] for name, index in frame["roles"]],
                        ],
                        "PARSED_NOT_WORLD_FACT",
                    ],
                    [
                        "Proposal",
                        identity("predicate-candidate-v1", event),
                        "PREDICATE_CANDIDATE",
                        event,
                        [predicate, "UNKNOWN"],
                        "NO_PERMANENT_PROMOTION",
                    ],
                ]
            )
            built[key] = prop
            claims.append((expr, aid, eid, scope))
            if self.feedback:
                # Delayed context re-ranks existing alternatives, without new support.
                old_types = self.space.atoms("Hypothesis")
                values = {
                    v for vs in arguments.values() for v in vs if isinstance(v, str)
                }
                for hypothesis in old_types[:4096]:
                    if hypothesis[2] not in values or hypothesis[3] not in {
                        "concept:vehicle",
                        "concept:animal",
                    }:
                        continue
                    concept = hypothesis[3]
                    cue = int(
                        (
                            concept == "concept:vehicle"
                            and any(
                                w in message.content.casefold()
                                for w in ("garage", "cooling", "repair", "mechanic")
                            )
                        )
                        or (
                            concept == "concept:animal"
                            and any(
                                w in message.content.casefold()
                                for w in ("prey", "forest", "stalk", "wild")
                            )
                        )
                    )
                    adds.append(
                        [
                            "Hypothesis",
                            identity(
                                "delayed-type-v1",
                                message.message_id,
                                hypothesis[2],
                                concept,
                            ),
                            hypothesis[2],
                            concept,
                            1.0 + cue,
                            "UNCALIBRATED_NOT_INDEPENDENT_EVIDENCE",
                            message.message_id,
                        ]
                    )
            return prop

        for f in frames:
            build(f)
        # Predicate schema is immutable and must be independent of missing roles.
        predicates = {a[1]: a for a in self.space.atoms("Predicate")}
        adds = [a for a in adds if a[0] != "Predicate" or a[1] not in predicates]
        adds = self._consistent_predicates(adds)
        if re.search(
            r"\b(actually|correction|instead)\b", message.content, re.I
        ) and not message.source_id.endswith(":unspecified"):
            old_messages = {a[1]: a for a in self.space.atoms("Message")}
            prior = self.current_claims(message.conversation_id)
            for expr, aid, eid, scope in claims:
                if (
                    scope[1] not in {"POSITIVE", "NEGATIVE"}
                    or scope[2] != "ASSERTED"
                    or scope[4:] != ("DIRECT", "UNQUOTED")
                ):
                    continue
                for old in prior:
                    old_a = old["assertion"]
                    old_m = old_messages.get(old_a[2])
                    old_expr = old["expression"]
                    if (
                        old_a[2] == message.message_id
                        or not old_m
                        or old_m[3] != message.source_id
                        or old_a[4] != scope[0]
                    ):
                        continue
                    if old_expr[1] != expr[1]:
                        continue
                    anchors = (
                        ("possessed",)
                        if expr[1] == "predicate:owns"
                        else ("patient", "participant")
                    )
                    matches = [
                        role(expr, k)
                        for k in anchors
                        if isinstance(role(expr, k), str)
                        and role(expr, k) != "UNKNOWN"
                        and role(expr, k) == role(old_expr, k)
                        and role(expr, k) not in uncertain
                    ]
                    if not matches:
                        continue
                    removes.append(["Active", old["evidence"]])
                    removes.extend(self.dependent_removals(old["evidence"]))
                    adds.append(
                        [
                            "Supersedes",
                            aid,
                            old_a[1],
                            "SOURCE_SCOPED_COMPOSITION_CORRECTION",
                        ]
                    )
        return adds, removes

    def _event_frames(self, doc):
        return event_frames(doc)

    @staticmethod
    def _consistent_predicates(adds):
        # Signature records admit named roles without asserting world semantics.
        out = []
        seen = set()
        for a in adds:
            if a[0] == "Predicate":
                if a[1] in seen:
                    continue
                seen.add(a[1])
                a = [*a[:3], ["Roles", "event", "NAMED_CONTEXTUAL_ROLES"], a[4]]
            out.append(a)
        return out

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
        own = occurrence(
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
        return self.space.apply(
            identity(
                "targeted-revision", message.message_id, assertion_id, roles, scope
            ),
            adds,
            removes,
        )

    def contextual_paths(self, conversation):
        expressions = [
            [
                "Relation",
                "predicate:owns",
                ["Arg", "event", V("ownership")],
                ["Arg", "owner", V("owner")],
                ["Arg", "possessed", V("referent")],
            ],
            [
                "Relation",
                "predicate:overheat",
                ["Arg", "event", V("overheat")],
                ["Arg", "participant", V("referent")],
            ],
            [
                "Relation",
                "predicate:visit",
                ["Arg", "event", V("visit")],
                ["Arg", "agent", V("agent")],
                ["Arg", "destination", V("destination")],
                ["Arg", "participant", V("referent")],
            ],
        ]
        pattern = [","]
        for i, expr in enumerate(expressions):
            mid, prop, aid, eid = [
                V(str(i) + suffix) for suffix in ("m", "p", "a", "e")
            ]
            pattern.extend(
                [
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
            )
        return self.space.query(
            pattern,
            [V("owner"), V("referent"), V("overheat"), V("visit"), V("destination")],
        )


def native_frames(space, context):
    claims = AtomPipeline(space).current_claims(context)
    meta = {p[4][0]: p[4] for p in space.atoms("Proposal") if p[2] == "EVENT_FRAME"}
    result = []
    for claim in claims:
        event = role(claim["expression"], "event")
        if event in meta:
            result.append(dict(claim, frame=meta[event]))
    return result


def normalized_graph(space, context):
    """Native readback with scoped ID renaming; event multiplicity is retained."""
    mentions = {p[4][2]: p[4] for p in space.atoms("Proposal") if p[2] == "MENTION_V1"}
    refs = {a[1]: a for a in space.atoms("Referent")}
    labels = {}
    groups = defaultdict(list)
    for key, m in mentions.items():
        groups[m[3]].append((m[0], m[1], key))
    for label, values in groups.items():
        for i, (_, _, key) in enumerate(sorted(values)):
            labels[key] = label if len(values) == 1 else label + "#" + str(i + 1)
    records = native_frames(space, context)
    props = {r["assertion"][3]: r for r in records}

    def rename(value, stack=()):
        if isinstance(value, list):
            return [rename(v, stack) for v in value]
        if value in labels:
            return labels[value]
        if value in refs and refs[value][4] == "SPEAKER":
            return "SOURCE:" + refs[value][3]
        if value in props:
            if value in stack:
                return "CYCLIC_UNKNOWN"
            return render(props[value], (*stack, value))
        return value

    def render(record, stack=()):
        expr = record["expression"]
        scope = record["assertion"][4:]
        return [
            record["frame"][2],
            [[a[1], rename(a[2], stack)] for a in expr[2:] if a[1] != "event"],
            rename(scope, stack),
        ]

    return sorted([render(r) for r in records], key=canonical)


def event_priority(space, context):
    """Bounded native uncertainty/dependency utility; not evidence or a posterior."""
    frames = native_frames(space, context)[:32]
    unresolved = sum(a[2] == "UNKNOWN" for r in frames for a in r["expression"][2:])
    events = {r["frame"][0] for r in frames}
    proposals = space.atoms("Proposal")
    ambiguous = sum(
        p[2] == "PREDICATE_CANDIDATE" and p[3] in events for p in proposals[:4096]
    )
    return min(32, len(frames) + 2 * unresolved + ambiguous) / max(1, len(frames))
