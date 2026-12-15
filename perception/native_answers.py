"""Lossless native assertion readback, version 15.

This is a projection of active native Support, never a second semantic store.
Occurrences remain collections of components; participants remain collections.
Model hypotheses are returned separately and cannot supply active evidence.
"""

from collections import defaultdict

from .atom_pipeline import AtomPipeline, role
from .atomspace import canonical

CONTRACT = "native-answers-v15"


def answers(space, context):
    occurrences = {a[1]: a for a in space.atoms("Occurrence")}
    evidence = {a[1]: a for a in space.atoms("Evidence")}
    references = defaultdict(list)
    for atom in space.atoms("Reference"):
        own = occurrences.get(atom[1])
        if own:
            references[atom[2]].append(
                dict(
                    occurrence=own[1],
                    message=own[2],
                    components=own[3],
                    kinds=own[5],
                    binding=atom[3],
                )
            )
    messages = {a[1]: a for a in space.atoms("Message") if a[2] == context}
    proposals = [p for p in space.atoms("Proposal") if p[3] in messages]
    hypotheses = [
        p
        for p in proposals
        if p[2]
        in {
            "ROLE_ASSIGNMENTS_V15",
            "ROLE_EVIDENCE",
            "COREFERENCE",
            "IDENTITY_HYPOTHESIS",
            "PREDICATE_ALTERNATIVES",
            "UNRESOLVED_REFERENCE",
            "JOINT_ASSIGNMENT",
        }
    ]
    result = []
    for claim in AtomPipeline(space).current_claims(context):
        expr, assertion = claim["expression"], claim["assertion"]
        bindings = []
        for arg in expr[2:]:
            if not isinstance(arg, list) or len(arg) != 3 or arg[0] != "Arg":
                continue
            name, value = arg[1:]
            if name == "event":
                continue
            values = (
                value[1:]
                if isinstance(value, list) and value[:1] == ["Participants"]
                else [value]
            )
            for position, participant in enumerate(values):
                bindings.append(
                    dict(
                        role=name,
                        participant=participant,
                        position=position,
                        occurrences=sorted(
                            references.get(participant, []), key=canonical
                        )
                        if isinstance(participant, str)
                        else [],
                    )
                )
        eid = claim["evidence"]
        ev = evidence.get(eid)
        own = occurrences.get(ev[3]) if ev else None
        unresolved = any(b["participant"] == "UNKNOWN" for b in bindings)
        result.append(
            dict(
                contract=CONTRACT,
                event=role(expr, "event"),
                predicate=expr[1],
                expression=expr,
                bindings=bindings,
                assertion=assertion[1],
                message=assertion[2],
                proposition=assertion[3],
                speaker=assertion[4],
                polarity=assertion[5],
                modality=assertion[6],
                time=assertion[7],
                attribution=assertion[8],
                quotation=assertion[9],
                active_evidence=[eid],
                evidence_occurrence=own,
                resolution="UNRESOLVED"
                if unresolved
                else "SOURCE_QUALIFIED_INTERPRETATION",
                hypotheses=[p for p in hypotheses if p[3] == assertion[2]],
            )
        )
    return dict(
        contract=CONTRACT,
        context=context,
        answers=sorted(result, key=canonical),
        hypotheses=hypotheses,
        support="ACTIVE_NATIVE_SUPPORT_ONLY",
    )


def role_readback(space, msg, doc):
    """UP head projection of the lossless contract; no nearest-role collapse.

    Full occurrences are retained by answers(). This adapter explicitly projects
    onto exact parser heads for the component task and retains all participants.
    """
    from experiments.semantic.cycle11_evaluate import ROLE_MAP

    tokens = {(t.idx, t.idx + len(t.text)): t.i for t in doc}
    metadata = {p[4][0]: p[4] for p in space.atoms("Proposal") if p[2] == "EVENT_FRAME"}
    actual = [set(), set(), set(), set()]
    for claim in answers(space, msg.conversation_id)["answers"]:
        own = claim["evidence_occurrence"]
        if not claim["event"] or not own:
            continue
        start = own[3][0][0]
        trigger = next((span for span in tokens if span[0] == start), None)
        if trigger is None:
            continue
        actual[0].add(trigger)
        event_args = []
        for binding in claim["bindings"]:
            name = binding["role"]
            if name in {"content", "kind"}:
                continue
            label = (
                name.split(":", 1)[1]
                if name.startswith("external:")
                else ROLE_MAP.get(name, "UNMAPPED:" + name)
            )
            rows = binding["occurrences"]
            precise = [
                r for r in rows if r["binding"] in {"ROLE_HEAD_ONLY", "ORACLE_HEAD"}
            ]
            spans = {
                tuple(r["components"][0])
                for r in precise or rows
                if len(r["components"]) == 1
                and tuple(r["components"][0]) in tokens
                and r["message"] == claim["message"]
            }
            if claim["event"] in metadata:
                indices = {
                    i
                    for n, i in metadata[claim["event"]][4]
                    if n == name or name == "argument"
                }
                spans = {s for s in spans if tokens[s] in indices}
            for span in spans:
                actual[1].add((trigger, span))
                actual[2].add((trigger, span, label))
                event_args.append((span, label))
        actual[3].add((trigger, tuple(sorted(set(event_args)))))
    return tuple(actual)


def matches(answer, expected):
    """Required fields are exact; absent/UNKNOWN is never an implicit wildcard."""
    return all(
        key in answer and answer[key] == value for key, value in expected.items()
    )
