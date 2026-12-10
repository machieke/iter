"""Opt-in contextual proposals; native atoms remain the only semantic authority."""

from __future__ import annotations

import re

from .atom_lattice import LatticeExtractor, occurrence
from .atom_pipeline import AtomPipeline, PRONOUNS, SELF, SIGNATURES
from .atomspace import canonical, identity, variable as V


class RankedLattice(LatticeExtractor):
    """Deterministic bounded ranking; containment is not duplicate identity."""

    def __init__(self, selection="ranked", budget=64):
        super().__init__(max_spans=512)
        if selection not in {
            "syntactic",
            "hierarchical",
            "ranked",
            "redundancy",
            "fixed",
        }:
            raise ValueError("Unknown span selection")
        if budget not in {32, 64, 96}:
            raise ValueError("Unadmitted span budget")
        self.selection, self.budget = selection, budget

    def extract(self, message, mode="hierarchical", aliases=()):
        mode = (
            self.selection
            if self.selection in {"syntactic", "fixed"}
            else "hierarchical"
        )
        doc, rows, edges, details = super().extract(message, mode, aliases)

        def rank(row):
            kinds = set(row["kinds"])
            score = max(
                [
                    {
                        "ENTITY": 8,
                        "KNOWLEDGE_ALIAS": 7,
                        "NOUN_PHRASE": 6,
                        "PROPN": 5,
                        "NOUN": 4,
                        "PRON": 4,
                        "VERB": 5,
                        "EVENT": 3,
                        "PROPOSITION": 2,
                    }.get(k, 1)
                    for k in kinds
                ]
            )
            return score

        if self.selection in {"ranked", "redundancy"}:
            remaining, chosen = list(rows), []
            while remaining and len(chosen) < self.budget:

                def key(row):
                    # Penalize only repeated surface AND kinds, never mere nesting.
                    repeated = sum(
                        row["surface"].casefold() == p["surface"].casefold()
                        and row["kinds"] == p["kinds"]
                        for p in chosen
                    )
                    penalty = min(2, repeated) if self.selection == "redundancy" else 0
                    return (-rank(row) + penalty, row["components"], row["id"])

                row = min(remaining, key=key)
                chosen.append(row)
                remaining.remove(row)
        else:
            chosen = sorted(
                rows,
                key=lambda r: (
                    not bool(
                        set(r["kinds"])
                        & {"ENTITY", "NOUN_PHRASE", "VERB", "KNOWLEDGE_ALIAS"}
                    ),
                    r["components"],
                    r["id"],
                ),
            )[: self.budget]
        selected = {r["id"] for r in chosen}
        details.update(
            selection=self.selection,
            budget=self.budget,
            retained=len(chosen),
            omitted=details["proposed"] - len(chosen),
        )
        return (
            doc,
            sorted(chosen, key=lambda r: r["components"]),
            [e for e in edges if e[1] in selected and e[2] in selected],
            details,
        )


def signature(token):
    """Observed type and local governor, not a purported lexical sense label."""
    return [
        token.ent_type_ or "UNKNOWN",
        token.head.text.casefold(),
        "SUBJECT" if token.dep_ in {"nsubj", "nsubjpass"} else "ARGUMENT",
    ]


class ContextPipeline(AtomPipeline):
    def __init__(
        self,
        space,
        extractor=None,
        *,
        recognition=True,
        discovery="contextual",
        coreference=True,
        selection="ranked",
        span_budget=64,
        attention=True,
        **kwargs,
    ):
        super().__init__(
            space, extractor or RankedLattice(selection, span_budget), **kwargs
        )
        if discovery not in {"none", "always", "alias", "contextual"}:
            raise ValueError("Unknown provisional discovery policy")
        self.recognition, self.discovery, self.coreference = (
            recognition,
            discovery,
            coreference,
        )
        self.attention = attention

    def _prior_focus(self, message):
        # A channel without a declared sender must not authorize cross-turn links.
        if message.source_id.endswith(":unspecified"):
            return []
        eligible = {
            a[1]
            for a in self.space.atoms("Message")
            if a[2] == message.conversation_id
            and a[3] == message.source_id
            and a[1] != message.message_id
            and a[4] <= message.timestamp
        }
        focus = [a for a in self.space.atoms("Focus") if a[3] in eligible]
        if not focus:
            return []
        latest = max(a[4] for a in focus)
        return sorted({a[2] for a in focus if a[4] == latest})[:8]

    def _identities(self, message, doc, rows):
        feedback = self.feedback
        self.feedback = feedback and self.recognition
        try:
            adds, refs, uncertain, speaker = super()._identities(message, doc, rows)
        finally:
            self.feedback = feedback
        replacement, links = {}, []
        observed = []
        # Intra-document candidate generation is bounded and explicitly typed.
        for token in doc:
            if token.i not in refs or token.text.casefold() in SELF | PRONOUNS:
                continue
            old = refs[token.i]
            surface = token.lemma_.casefold()
            # A matching name alone cannot link: entity type, separate sentence,
            # direct scope and absence of an explicit distractor are also required.
            candidates = []
            if self.coreference and token.ent_type_ and '"' not in token.sent.text:
                candidates = [
                    r
                    for t, r in observed[-32:]
                    if t.lemma_.casefold() == surface
                    and t.ent_type_ == token.ent_type_
                    and t.sent.start != token.sent.start
                    and '"' not in t.sent.text
                ]
            if re.search(r"\b(another|different|other)\b", token.sent.text, re.I):
                candidates = []
            candidates = sorted(set(candidates))
            if len(candidates) == 1:
                replacement[old] = candidates[0]
                refs[token.i] = candidates[0]
                own = occurrence(message, [[token.idx, token.idx + len(token.text)]])
                links.append(
                    [
                        "Proposal",
                        identity("context-link", own["id"], candidates[0]),
                        "TYPE_SENTENCE_LINK",
                        own["id"],
                        candidates[0],
                        "HYPOTHESIS_NOT_INDEPENDENT_EVIDENCE",
                    ]
                )
            observed.append((token, refs[token.i]))
        # Restrict replacement to referent-valued fields; immutable old referents
        # remain as unresolved alternatives rather than being deleted or merged.
        for atom in adds:
            if atom[0] == "Reference" and atom[2] in replacement:
                atom[2], atom[3] = replacement[atom[2]], "TYPE_CONTEXT_HYPOTHESIS"
            elif atom[0] == "Focus" and atom[2] in replacement:
                atom[2] = replacement[atom[2]]
        concept_map = {}
        provisional = {
            a[1]: a for a in adds if a[0] == "Concept" and a[3] == "PROVISIONAL"
        }
        existing = {a[1]: a for a in self.space.atoms("Concept")}
        for hypothesis in list(adds):
            if hypothesis[0] == "Hypothesis":
                candidate = existing.get(hypothesis[3])
                if (
                    candidate
                    and candidate[3] == "PROVISIONAL"
                    and candidate[1] not in provisional
                ):
                    provisional[candidate[1]] = candidate
                    adds.append(list(candidate))
        for old, atom in provisional.items():
            tokens = [t for t in doc if t.lemma_.casefold() == atom[2]]
            # Multiple incompatible uses stay unresolved; no arbitrary sense choice.
            contexts = sorted({canonical(signature(t)) for t in tokens})
            if self.discovery == "none":
                concept_map[old] = "UNKNOWN"
            elif self.discovery == "always":
                concept_map[old] = identity(
                    "provisional-concept-v2",
                    message.conversation_id,
                    message.message_id,
                    atom[2],
                )
            elif self.discovery == "contextual":
                concept_map[old] = identity(
                    "provisional-concept-v2", message.conversation_id, atom[2], contexts
                )
        revised = []
        for atom in adds:
            atom = list(atom)
            if atom[0] in {"Concept", "Alias"} and atom[1] in concept_map:
                target = concept_map[atom[1]]
                if target == "UNKNOWN":
                    continue
                atom[1] = target
            if atom[0] == "Hypothesis":
                atom[2] = replacement.get(atom[2], atom[2])
                atom[3] = concept_map.get(atom[3], atom[3])
                # Message identity avoids conflicts when a referent is reused.
                atom[1] = identity(
                    "type-hypothesis-v2", message.message_id, atom[2], atom[3]
                )
            revised.append(atom)
            if atom[0] == "Concept" and atom[3] == "PROVISIONAL":
                state = "REUSED" if atom[1] in existing else "PROPOSED"
                # State depends on prior messages, not a partial stage replay.
                previous = [
                    p
                    for p in self.space.atoms("Proposal")
                    if p[2] == "CONCEPT_OCCURRENCE"
                    and p[3] == atom[1]
                    and p[4] != message.message_id
                ]
                state = "REUSED" if previous else "PROPOSED"
                revised += [
                    [
                        "Proposal",
                        identity("concept-lifecycle", message.message_id, atom[1]),
                        "CONCEPT_OCCURRENCE",
                        atom[1],
                        message.message_id,
                        state,
                    ]
                ]
        return revised + links, refs, uncertain, speaker

    def _commit(self, message, stage, adds, removes=()):
        if stage == 3 and self.feedback and self.attention:
            from .context_attention import spread

            activation, _ = spread(
                self.space, message.conversation_id, message.message_id
            )
            adds = [*adds, *activation]
        if stage == 2:
            concepts = {
                a[3] for a in adds if a[0] == "Hypothesis" and a[3] != "UNKNOWN"
            }
            adds = [
                *adds,
                *[
                    [
                        "Proposal",
                        identity("concept-active", message.message_id, c),
                        "CONCEPT_OCCURRENCE",
                        c,
                        message.message_id,
                        "ACTIVE_OBSERVATION",
                    ]
                    for c in sorted(concepts)
                ],
            ]
        return super()._commit(message, stage, adds, removes)

    def _assertions(self, message, doc, refs, uncertain, speaker):
        adds, removes = super()._assertions(message, doc, refs, uncertain, speaker)
        # Unknown predicate lemmas are scoped proposals, never global ontology IDs.
        predicates = {
            a[1]: "predicate:" + identity("provisional", message.conversation_id, a[1])
            for a in adds
            if a[0] == "Predicate" and a[1][10:] not in SIGNATURES
        }

        # Rebuild dependent IDs together rather than mutate an existing identity.
        def replace(value):
            if isinstance(value, list):
                return [replace(x) for x in value]
            return predicates.get(value, value) if isinstance(value, str) else value

        adds = [replace(a) for a in adds]
        # Recompute dependent identities after scoping provisional predicates.
        # Nested content edges form a bounded parser tree; resolve children first.
        propositions = {a[1]: a for a in adds if a[0] == "Proposition"}
        resolved = {}

        def rekey(value, stack=()):
            if isinstance(value, list):
                return [rekey(x, stack) for x in value]
            if isinstance(value, str) and value in propositions:
                if value in stack:
                    raise ValueError("Cyclic proposition content")
                if value not in resolved:
                    expr = rekey(propositions[value][3], (*stack, value))
                    resolved[value] = identity("proposition", message.message_id, expr)
                return resolved[value]
            return value

        for key in propositions:
            rekey(key)
        assertions = {}
        evidence = {}
        for atom in adds:
            if atom[0] == "Assertion":
                prop = resolved.get(atom[3], atom[3])
                assertions[atom[1]] = identity("assertion", prop, atom[4:])
                old = identity("evidence", message.message_id, atom[3], tuple(atom[4:]))
                evidence[old] = identity(
                    "evidence", message.message_id, prop, tuple(atom[4:])
                )
        mapping = {**resolved, **assertions, **evidence}

        def apply_ids(value):
            if isinstance(value, list):
                return [apply_ids(x) for x in value]
            return mapping.get(value, value) if isinstance(value, str) else value

        adds = [apply_ids(a) for a in adds]
        if message.source_id.endswith(":unspecified"):
            removes = []
            adds = [a for a in adds if a[0] != "Supersedes"]
        return adds, removes

    def _scope(self, message, token, references, speaker):
        scoped = list(super()._scope(message, token, references, speaker))
        # A conditional with no modal auxiliary still cannot revise an assertion.
        if any(t.lower_ in {"if", "unless"} for t in token.sent):
            scoped[2] = "POSSIBLE"
        stack, at_target = [], []
        pairs = {"“": "”", "‘": "’"}
        for i, char in enumerate(message.content):
            if i == token.idx:
                at_target = list(stack)
            if char in {'"', "'", "‘", "’", "“", "”"}:
                if (
                    char in {"'", "’"}
                    and i > 0
                    and i + 1 < len(message.content)
                    and message.content[i - 1].isalnum()
                    and message.content[i + 1].isalnum()
                ):
                    continue
                if stack and char == stack[-1]:
                    stack.pop()
                elif char in pairs:
                    stack.append(pairs[char])
                elif char in {'"', "'"}:
                    stack.append(char)
                else:
                    # Malformed closing quote is explicitly unknown.
                    stack.append("UNMATCHED")
        scoped[5] = "UNKNOWN" if stack else "QUOTED" if at_target else "UNQUOTED"
        return tuple(scoped)

    def withdraw(self, message_id):
        receipt = super().withdraw(message_id)
        concepts = {
            p[3]
            for p in self.space.atoms("Proposal")
            if p[2] == "CONCEPT_OCCURRENCE" and p[4] == message_id
        }
        if concepts:
            self.space.apply(
                identity("lifecycle-withdraw", message_id),
                [
                    [
                        "Proposal",
                        identity("lifecycle-withdraw", message_id, c),
                        "CONCEPT_OCCURRENCE",
                        c,
                        message_id,
                        "WITHDRAWN",
                    ]
                    for c in sorted(concepts)
                ],
            )
        return receipt


def contextual_snapshot(space, context, limit=16):
    """Native active readback, not a Python semantic cache."""
    pipeline = AtomPipeline(space)
    claims = pipeline.current_claims(context)
    claims.sort(key=lambda c: (c["assertion"][2], c["assertion"][1]))
    return dict(
        authority="PeTTa &iter-perception",
        context=context,
        epistemic_status="UNTRUSTED_CONTEXTUAL_OBSERVATIONS",
        claims=claims[-limit:],
        omitted=max(0, len(claims) - limit),
        calibration="UNAVAILABLE",
    )
