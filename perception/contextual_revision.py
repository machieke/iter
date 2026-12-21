"""Bounded native observation/interpretation lifecycle for the v17 opt-in profile."""

import json
import re

from .atomspace import canonical, identity, variable as V
from .atom_pipeline import role

CONTRACT = "contextual-revision-v17"
BASE = "CONTEXTUAL_BASE_V17"
BINDING = "CONTEXTUAL_BINDING_V17"
JUSTIFICATION = "CONTEXTUAL_JUSTIFICATION_V17"
OP = "revise-context"
CAPACITY = "CONTEXTUAL_CAPACITY_V17"


def records(space, kind):
    return [
        (p, json.loads(p[4]))
        for p in space.query(
            ["Proposal", V("p"), kind, V("m"), V("value"), V("s")], limit=1024
        )
    ]


def contains(value, item):
    return (
        value == item
        or isinstance(value, list)
        and any(contains(v, item) for v in value)
    )


def capture_bases(pipeline, message, atoms):
    """Historical original observation, without an additional active assertion."""
    propositions = {a[1]: a for a in atoms if a[0] == "Proposition"}
    assertions = {a[1]: a for a in atoms if a[0] == "Assertion"}
    evidence = {a[1]: a for a in atoms if a[0] == "Evidence"}
    bindings = [
        json.loads(a[4]) for a in atoms if a[0] == "Proposal" and a[2] == BINDING
    ]
    additions = []
    for support in [a for a in atoms if a[0] == "Support"]:
        assertion = assertions[support[2]]
        proposition = propositions[assertion[3]]
        for binding in bindings:
            if not contains(proposition[3], binding["participant"]):
                continue
            data = dict(
                assertion=assertion,
                proposition=proposition,
                support=support,
                evidence=evidence[support[1]],
                binding=binding,
                event=role(proposition[3], "event"),
                occurrence=binding["occurrence"],
                source_version=pipeline.version(message.message_id),
                context=message.conversation_id,
            )
            additions.append(
                [
                    "Proposal",
                    identity(BASE, assertion[1], binding["occurrence"]),
                    BASE,
                    message.message_id,
                    canonical(data),
                    "RECOVERABLE_OBSERVATION_NOT_SUPPORT",
                ]
            )
    return additions


def active(space):
    return {a[1] for a in space.atoms("Active")}


def base_for(space, oid):
    found = [d for _, d in records(space, BASE) if d["occurrence"] == oid]
    if len(found) > 16:
        raise ValueError(
            "REVISION_CAPACITY: at most sixteen affected events per occurrence"
        )
    return found


def revision_work(space, context=None):
    pattern = [
        ",",
        ["Occurrence", V("o"), V("m"), V("s"), V("t"), V("k")],
        ["Work", V("o"), V("v"), OP, V("c"), V("rank")],
    ]
    if context is not None:
        pattern.append(
            ["Message", V("m"), context, V("author"), V("time"), V("text"), V("seq")]
        )
    return space.query(
        pattern, [V("m"), ["Work", V("o"), V("v"), OP, V("c"), V("rank")]], limit=257
    )


def schedule(pipeline, oid, cause, *, retire=False, excluded=()):
    bases = base_for(pipeline.space, oid)
    alive = active(pipeline.space) - set(excluded)
    bases = [d for d in bases if d["source_version"] in alive]
    if not bases:
        return [], []
    source = bases[0]["source_version"]
    old = [w for _, w in revision_work(pipeline.space) if w[1] == oid]
    rank = int(identity("revision-sequence", oid, cause, old).split(":")[1][:12], 16)
    work = ["Work", oid, source, OP, pipeline.operation_contract, rank]
    adds = [work]
    removes = list(old)
    if retire:
        events = {d["event"] for d in bases}
        for claim in pipeline.current_claims(bases[0]["context"]):
            if role(claim["expression"], "event") in events:
                removes.extend(
                    [
                        ["Active", claim["evidence"]],
                        *pipeline.dependent_removals(claim["evidence"]),
                    ]
                )
        removes.extend(
            ["Active", p[1]]
            for p, d in records(pipeline.space, BINDING)
            if d["occurrence"] == oid and p[1] in alive
        )
    return adds, removes


def withdrawal_work(pipeline, version):
    """Schedule only interpretations whose actual dependency path was affected."""
    bases = records(pipeline.space, BASE)
    dependencies = pipeline.space.atoms("DependsOn")
    affected = {version}
    for _ in range(16):
        extra = {a[1] for a in dependencies if a[2] in affected} - affected
        if not extra:
            break
        affected.update(extra)
        if len(affected) > 256:
            raise ValueError("REVISION_CAPACITY: dependency fanout exceeds 256")
    else:
        raise ValueError("REVISION_CAPACITY: dependency depth exceeds sixteen")
    targets = {
        d["occurrence"]
        for _, d in bases
        if d["support"][1] in affected
        or d["source_version"] == version
        or version in d["binding"]["dependencies"]
    }
    targets.update(
        d["occurrence"]
        for p, d in records(pipeline.space, JUSTIFICATION)
        + records(pipeline.space, CAPACITY)
        if p[1] in affected
    )
    targets.update(
        d["occurrence"] for p, d in records(pipeline.space, BINDING) if p[1] in affected
    )
    # Current interpreted supports carry the occurrence in their Evidence record.
    targets.update(a[3] for a in pipeline.space.atoms("Evidence") if a[1] in affected)
    adds, removes = [], []
    for oid in sorted(targets):
        a, r = schedule(pipeline, oid, ["withdrawal", version], excluded=[version])
        adds.extend(a)
        removes.extend(r)
    return adds, removes


def clarification(pipeline, message):
    match = re.fullmatch(
        r'\s*By\s+["\']?(she|he|it|they)["\']?\s*,?\s+I\s+meant\s+([\w -]+)\.\s*',
        message.content,
        re.I,
    )
    if not match:
        return [], [], []
    pronoun, name = (v.casefold().strip() for v in match.groups())
    alive = active(pipeline.space)
    messages = {
        m[1]: m
        for m in pipeline.space.query(
            [
                "Message",
                V("m"),
                message.conversation_id,
                message.source_id,
                V("t"),
                V("x"),
                V("q"),
            ],
            limit=257,
        )
    }
    occurrences = {
        o[1]: o for o in pipeline.space.atoms("Occurrence") if o[2] in messages
    }
    targets = {
        d["occurrence"]: d
        for _, d in records(pipeline.space, BASE)
        if d["source_version"] in alive
        and d["assertion"][2] in messages
        and messages[d["assertion"][2]][4] <= message.timestamp
        and d["occurrence"] in occurrences
        and occurrences[d["occurrence"]][4].casefold() == pronoun
    }
    if len(targets) != 1:
        return [], [], []
    oid, base = next(iter(targets.items()))
    version = pipeline.version(message.message_id)
    jid = identity(JUSTIFICATION, oid, version)
    if pipeline.space.query(
        ["Proposal", jid, JUSTIFICATION, message.message_id, V("v"), V("s")]
    ):
        return [], [], []
    binding = base["binding"]
    if getattr(pipeline, "contracts18", False):
        current = [
            d
            for p, d in records(pipeline.space, BINDING)
            if d["occurrence"] == oid and p[1] in alive
        ]
        if len(current) != 1:
            # Never authorize against an obsolete or pending inventory.
            return [], [], []
        binding = current[0]
    candidates = [
        occurrences[c]
        for c in binding["eligible"]
        if c in occurrences and occurrences[c][4].casefold() == name
    ]
    existing = [
        p
        for p, d in records(pipeline.space, JUSTIFICATION)
        if d["occurrence"] == oid and p[1] in alive
    ]
    if not binding["admission_complete"] or len(candidates) != 1 or len(existing) >= 2:
        reason = (
            "CLARIFICATION_CAPACITY" if len(existing) >= 2 else "CAPACITY_OR_INELIGIBLE"
        )
        rid = identity("clarification-rejected", oid, version)
        dependencies = [base["source_version"], version]
        detail = dict(
            occurrence=oid,
            reason=reason,
            candidate_bound=16,
            clarification_bound=2,
            dependencies=dependencies,
        )
        adds = [
            [
                "Proposal",
                rid,
                CAPACITY,
                message.message_id,
                canonical(detail),
                "UNRESOLVED_NOT_SUPPORT",
            ],
            ["Active", rid],
            *[["DependsOn", rid, v] for v in dependencies],
        ]
        more, removes = schedule(pipeline, oid, ["capacity", rid], retire=True)
        return adds + more, removes, [["Active", v] for v in dependencies]
    candidate = candidates[0]
    dependencies = sorted(
        {base["source_version"], pipeline.version(candidate[2]), version}
    )
    detail = dict(
        occurrence=oid,
        antecedent=candidate[1],
        clarification_message=message.message_id,
        source_version=version,
        dependencies=dependencies,
        context=message.conversation_id,
    )
    adds = [
        [
            "Proposal",
            jid,
            JUSTIFICATION,
            message.message_id,
            canonical(detail),
            "AUTHORIZED_REVERSIBLE_NOT_SUPPORT",
        ],
        ["Active", jid],
        *[["DependsOn", jid, v] for v in dependencies],
    ]
    more, removes = schedule(pipeline, oid, ["clarification", jid], retire=True)
    return adds + more, removes, [["Active", v] for v in dependencies]


def prepare(pipeline, message, work, budget):
    """Recompute current alternatives and support paths, then guard publication."""
    from .contextual_binding import reference

    budget.check()
    oid = work[1]
    bases = base_for(pipeline.space, oid)
    alive = active(pipeline.space)
    bases = [d for d in bases if d["source_version"] == work[2] and work[2] in alive]
    if not bases:
        raise ValueError("STALE_REVISION: original observation inactive")
    base = bases[0]
    rows = pipeline.rows(message.message_id)
    observed = next(r for r in rows if r["id"] == oid)
    doc = pipeline.extractor.parse(message)
    token = doc[observed["head"]]
    participant, provenance, _ = reference(
        pipeline, message, doc, token, observed, base["binding"]["original_participant"]
    )
    proposal = next(p for p in provenance if p[0] == "Proposal" and p[2] == BINDING)
    detail = json.loads(proposal[4])
    eligible = set(detail["eligible"])
    paths = [
        (p, d)
        for p, d in records(pipeline.space, JUSTIFICATION)
        if d["occurrence"] == oid
        and p[1] in alive
        and all(v in alive for v in d["dependencies"])
        and d["antecedent"] in eligible
    ]
    if len(paths) > 2:
        raise ValueError("REVISION_CAPACITY: more than two eligible clarifications")
    choices = {d["antecedent"] for _, d in paths}
    blocked = [
        p
        for p, d in records(pipeline.space, CAPACITY)
        if d["occurrence"] == oid and p[1] in alive
    ]
    if blocked:
        participant = detail["original_participant"]
        detail.update(
            participant=participant,
            antecedent=None,
            status="UNRESOLVED_REFERENCE",
            reason="CLARIFICATION_CAPACITY_OR_INELIGIBLE",
            clarification_complete=False,
        )
    elif len(choices) == 1 and detail["admission_complete"]:
        antecedent = next(iter(choices))
        if getattr(pipeline, "contracts19", False):
            from .native_reference import resolve, public

            candidate = pipeline.space.query(
                ["Occurrence", antecedent, V("m"), V("s"), V("t"), V("k")], limit=2
            )
            version = (
                pipeline.version(candidate[0][2]) if len(candidate) == 1 else "MISSING"
            )
            resolution = resolve(pipeline, antecedent, version, message)
            pipeline._reference_guards.extend(resolution["guards"])
            detail["reference_contract"] = "native-reference-v19"
            detail["reference_resolution"] = public(resolution)
            detail["dependencies"] = sorted(
                set(detail["dependencies"]) | set(resolution["dependencies"])
            )
            participant = resolution["referent"] or detail["original_participant"]
            detail.update(
                participant=participant,
                antecedent=antecedent if resolution["referent"] else None,
                status="SUPPORTED_CONTEXTUAL_REFERENCE"
                if resolution["referent"]
                else "UNRESOLVED_REFERENCE",
                reason="AUTHORIZED_REMAINING_JUSTIFICATIONS"
                if resolution["referent"]
                else "NATIVE_REFERENCE_" + resolution["status"],
                conflict=resolution["status"] == "CONFLICT",
            )
        else:
            refs = pipeline.space.query(
                ["Reference", antecedent, V("r"), "ROLE_HEAD_ONLY", V("m")], V("r"), 17
            )
            if len(set(refs)) != 1:
                raise ValueError(
                    "REVISION_REFERENCE: ambiguous antecedent native identity"
                )
            participant = refs[0]
            detail.update(
                participant=participant,
                antecedent=antecedent,
                status="SUPPORTED_CONTEXTUAL_REFERENCE",
                reason="AUTHORIZED_REMAINING_JUSTIFICATIONS",
            )
    elif len(choices) > 1:
        participant = detail["original_participant"]
        detail.update(
            participant=participant,
            antecedent=None,
            status="UNRESOLVED_REFERENCE",
            reason="CONFLICTING_AUTHORIZED_CLARIFICATIONS",
            conflict=True,
        )
    detail["support_paths"] = [dict(id=p[1], **d) for p, d in paths]
    # Required dependencies describe the interpretation's base; path-specific
    # clarification requirements belong to separate Support paths, not an AND union.
    detail["dependencies"] = sorted(set(detail["dependencies"]) | {work[2]})
    bid = identity(CONTRACT, oid, detail)
    additions = [
        [
            "Proposal",
            bid,
            BINDING,
            message.message_id,
            canonical(detail),
            "REVERSIBLE_NOT_SUPPORT",
        ],
        ["Active", bid],
        *[["DependsOn", bid, v] for v in detail["dependencies"]],
        ["Reference", oid, participant, "ROLE_HEAD_ONLY", message.message_id],
    ]
    if detail.get("antecedent"):
        antecedent = detail["antecedent"]
        occurrence = pipeline.space.query(
            ["Occurrence", antecedent, V("m"), V("s"), V("t"), V("k")]
        )[0]
        additions.append(
            [
                "Reference",
                antecedent,
                participant,
                "CONTEXTUAL_ANTECEDENT_V17",
                occurrence[2],
            ]
        )
    removes = [
        ["Active", p[1]]
        for p, d in records(pipeline.space, BINDING)
        if d["occurrence"] == oid and p[1] in alive
    ]
    guards = [["Active", v] for v in detail["dependencies"]]
    guards.extend(["Active", p[1]] for p, _ in paths)
    guards.extend(["Active", p[1]] for p in blocked)
    events = {d["event"] for d in bases}
    for claim in pipeline.current_claims(message.conversation_id):
        if role(claim["expression"], "event") in events:
            removes.extend(
                [
                    ["Active", claim["evidence"]],
                    *pipeline.dependent_removals(claim["evidence"]),
                ]
            )

    def replace(value, old):
        return (
            [replace(v, old) for v in value]
            if isinstance(value, list)
            else participant
            if value == old
            else value
        )

    for original in bases:
        expr = replace(original["proposition"][3], original["binding"]["participant"])
        prop = identity("proposition-v17", original["assertion"][1], expr)
        aid = identity("assertion-v17", prop, original["assertion"][4:])
        additions.extend(
            [
                ["Proposition", prop, message.message_id, expr],
                [
                    "Assertion",
                    aid,
                    message.message_id,
                    prop,
                    *original["assertion"][4:],
                ],
                ["Supersedes", aid, original["assertion"][1], CONTRACT],
            ]
        )
        supporting = (
            paths
            if len(choices) == 1
            and detail["admission_complete"]
            and not blocked
            and (
                not getattr(pipeline, "contracts19", False) or detail.get("antecedent")
            )
            else [(None, dict(dependencies=detail["dependencies"]))]
        )
        for path, data in supporting:
            eid = identity(
                "interpretation-support-v17",
                aid,
                path[1] if path else "remaining-observation",
            )
            additions.extend(
                [
                    ["Evidence", eid, message.message_id, oid],
                    [
                        "Support",
                        eid,
                        aid,
                        message.message_id,
                        original["support"][4],
                        CONTRACT,
                    ],
                    ["Active", eid],
                    *[
                        ["DependsOn", eid, v]
                        for v in sorted(
                            set(data["dependencies"])
                            | set(
                                detail.get("reference_resolution", {}).get(
                                    "dependencies", []
                                )
                            )
                        )
                    ],
                ]
            )
    # Do not remove and add the same Active atom: native deltas add before remove.
    restored = {canonical(a) for a in additions}
    removes = [a for a in removes if canonical(a) not in restored]
    return pipeline._ticket(
        message,
        work,
        additions,
        dict(
            contract=CONTRACT,
            eligible=len(eligible),
            support_paths=len(paths),
            conflict=len(choices) > 1,
        ),
        remove=removes,
        require=guards,
    )
