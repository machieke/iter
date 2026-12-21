"""Bounded, source-qualified native references for the opt-in v19 contract.

Active projection records and per-occurrence epochs are operational state.
They neither assert entity equality nor supply independent observational support.
"""

import json
from .atomspace import canonical, identity, variable as V

CONTRACT = "native-reference-v19"
PROJECTION = "REFERENCE_PROJECTION_V19"
EPOCH = "REFERENCE_EPOCH_V19"
LIMIT = 16


def current(space, kind, oid, limit=17):
    return space.query(
        [
            ",",
            ["Proposal", V("p"), kind, oid, V("data"), "OPERATIONAL_NOT_SUPPORT"],
            ["Active", V("p")],
        ],
        ["Proposal", V("p"), kind, oid, V("data"), "OPERATIONAL_NOT_SUPPORT"],
        limit=limit,
    )


def no_current(kind, oid):
    return [
        ",",
        ["Proposal", V("p"), kind, oid, V("data"), "OPERATIONAL_NOT_SUPPORT"],
        ["Active", V("p")],
    ]


def _resolve(pipeline, occurrence, version, message):
    """Resolve existing native identity; return exact guards for publication."""
    space = pipeline.space
    result = dict(
        contract=CONTRACT,
        status="MISSING",
        referent=None,
        dependencies=[],
        guards=[],
        projection_ids=[],
    )
    occurrences = space.query(
        ["Occurrence", occurrence, V("m"), V("s"), V("t"), V("k")], limit=2
    )
    if len(occurrences) != 1:
        result["status"] = "CONFLICT" if occurrences else "MISSING"
        return result
    observed = occurrences[0]
    mid = observed[2]
    sources = space.query(
        ["Message", mid, V("c"), V("a"), V("t"), V("x"), V("q")], limit=2
    )
    if len(sources) != 1:
        return result
    source = sources[0]
    if (
        source[2] != message.conversation_id
        or source[3] != message.source_id
        or source[4] > message.timestamp
    ):
        result["status"] = "STALE_OR_UNAUTHORIZED"
        return result
    try:
        actual = pipeline.version(mid)
    except ValueError:
        actual = None
    if actual != version or not space.query(["Active", version], limit=1):
        result["status"] = "STALE_OR_WITHDRAWN"
        return result
    if space.query(
        [
            "Proposal",
            version,
            "EVIDENCE_VERSION",
            mid,
            "withdraw-source",
            "ACTIVE_INPUT",
        ],
        limit=1,
    ):
        result["status"] = "STALE_OR_WITHDRAWN"
        return result
    profile = pipeline.profile["id"]
    matching = space.query(
        [
            "Proposal",
            V("p"),
            "SOURCE_PROFILE",
            mid,
            [version, profile],
            "OPERATIONAL_NOT_SUPPORT",
        ],
        limit=2,
    )
    epochs = current(space, EPOCH, occurrence, 2)
    if len(epochs) != 1 or not matching:
        result["status"] = "CONFLICT" if len(epochs) > 1 else "MISSING"
        return result
    epoch = epochs[0]
    data = json.loads(epoch[4])
    if data["source_version"] != version or data["profile"] != profile:
        result["status"] = "STALE_PROJECTION"
        return result
    result["dependencies"] = [version, epoch[1]]
    result["guards"] = [
        observed,
        source,
        matching[0],
        epoch,
        ["Active", epoch[1]],
        ["Active", version],
        ["Active", profile],
    ]
    projections = current(space, PROJECTION, occurrence)
    if len(projections) > LIMIT:
        result["status"] = "CAPACITY"
        return result
    refs = {}
    for atom in projections:
        data = json.loads(atom[4])
        if (
            data["source_version"] != version
            or data["profile"] != profile
            or data["message"] != mid
        ):
            result["status"] = "STALE_PROJECTION"
            return result
        ref = data["referent"]
        mapping = ["Reference", occurrence, ref, "ROLE_HEAD_ONLY", mid]
        native = space.query(
            ["Referent", ref, message.conversation_id, V("o"), "PROVISIONAL_NIL"],
            limit=2,
        )
        if not space.query(mapping, limit=1) or len(native) != 1:
            result["status"] = "MISSING"
            return result
        refs[ref] = True
        result["guards"].extend([atom, ["Active", atom[1]], mapping, native[0]])
        result["projection_ids"].append(atom[1])
    if len(refs) > 1:
        result["status"] = "CONFLICT"
        return result
    if refs:
        result.update(status="RESOLVED_ROLE", referent=next(iter(refs)))
        return result
    local = space.query(
        ["Reference", occurrence, V("r"), "OCCURRENCE_LOCAL_ONLY", mid], limit=17
    )
    if len(local) > LIMIT:
        result["status"] = "CAPACITY"
        return result
    ids = {atom[2] for atom in local}
    if len(ids) > 1:
        result["status"] = "CONFLICT"
        return result
    if ids:
        ref = next(iter(ids))
        native = [
            "Referent",
            ref,
            message.conversation_id,
            occurrence,
            "PROVISIONAL_NIL",
        ]
        if space.query(native, limit=1):
            result.update(status="RESOLVED_LOCAL", referent=ref)
            result["guards"].extend([local[0], native])
    return result


def resolve(pipeline, occurrence, version, message):
    try:
        return _resolve(pipeline, occurrence, version, message)
    except RuntimeError as error:
        if "query_bound_exceeded" not in str(error):
            raise
        return dict(
            contract=CONTRACT,
            status="CAPACITY",
            referent=None,
            dependencies=[],
            guards=[],
            projection_ids=[],
        )


def public(result):
    return {k: v for k, v in result.items() if k != "guards"}


def projection_ticket(pipeline, message, ticket):
    """Publish current assignment provenance and invalidate dependent interpretations."""
    space = pipeline.space
    profile, version = pipeline.profile["id"], pipeline.version(message.message_id)
    references = [
        a
        for a in ticket["add"]
        if a[0] == "Reference"
        and a[3] in {"ROLE_HEAD_ONLY", "OCCURRENCE_LOCAL_ONLY"}
        and a[4] == message.message_id
    ]
    if not references:
        return ticket
    rows = {r["id"]: r for r in pipeline.rows(message.message_id)}
    assignment = next(
        (a for a in ticket["add"] if a[0] == "Proposal" and a[2] == "JOINT_ASSIGNMENT"),
        None,
    )
    for oid in sorted({a[1] for a in references}):
        epochs = current(space, EPOCH, oid, 2)
        if len(epochs) > 1:
            raise ValueError("REFERENCE_CONFLICT: multiple current occurrence epochs")
        old_epoch = epochs[0] if epochs else None
        old = current(space, PROJECTION, oid)
        if len(old) > LIMIT:
            raise ValueError("REFERENCE_CAPACITY: projection bound")
        role = [a for a in references if a[1] == oid and a[3] == "ROLE_HEAD_ONLY"]
        replacements = []
        retired = []
        for ref in role:
            head = rows[oid]["head"]
            selected = (
                next((r[1] for r in assignment[4][2] if r[0] == head), oid)
                if assignment
                else oid
            )
            slot = (
                [assignment[4][1], head] if assignment else ["contextual-revision", oid]
            )
            data = dict(
                occurrence=oid,
                message=message.message_id,
                source_version=version,
                profile=profile,
                selected_occurrence=selected,
                referent=ref[2],
                slot=slot,
                assignment=assignment[1] if assignment else ticket["id"],
            )
            pid = identity(PROJECTION, data)
            replacements.append(
                [
                    "Proposal",
                    pid,
                    PROJECTION,
                    oid,
                    canonical(data),
                    "OPERATIONAL_NOT_SUPPORT",
                ]
            )
            for existing in old:
                previous = json.loads(existing[4])
                if (
                    assignment is None
                    or previous["slot"] == slot
                    or previous["slot"][0] == "contextual-revision"
                    or previous["source_version"] != version
                ):
                    retired.append(existing)
        active = {a[1]: a for a in old if a not in retired}
        active.update({a[1]: a for a in replacements})
        if len(active) > LIMIT:
            raise ValueError("REFERENCE_CAPACITY: projection bound")
        mapping = sorted(active)
        previous_data = json.loads(old_epoch[4]) if old_epoch else {}
        if (
            old_epoch
            and previous_data.get("projections") == mapping
            and previous_data.get("source_version") == version
            and previous_data.get("profile") == profile
        ):
            continue
        data = dict(
            source_version=version,
            profile=profile,
            projections=mapping,
            previous=old_epoch[1] if old_epoch else None,
        )
        eid = identity(EPOCH, oid, data)
        ticket["add"].extend(
            [
                [
                    "Proposal",
                    eid,
                    EPOCH,
                    oid,
                    canonical(data),
                    "OPERATIONAL_NOT_SUPPORT",
                ],
                ["Active", eid],
                ["DependsOn", eid, version],
            ]
        )
        ticket["add"].extend(replacements)
        for atom in replacements:
            ticket["add"].extend([["Active", atom[1]], ["DependsOn", atom[1], version]])
        ticket["remove"].extend(["Active", a[1]] for a in retired if a[1] not in active)
        if old_epoch:
            from .contextual_revision import withdrawal_work, BASE, BINDING, OP

            old_id = old_epoch[1]
            ticket["require"].append(["Active", old_id])
            ticket["remove"].extend(
                [["Active", old_id], *pipeline.dependent_removals(old_id)]
            )
            adds, removes = withdrawal_work(pipeline, old_id)
            ticket["add"].extend(adds)
            ticket["remove"].extend(removes)
            # A same-ticket initial interpretation may have observed the old
            # absence of a role projection. Keep its base but expose pending work.
            affected = {
                a[1] for a in ticket["add"] if a[0] == "DependsOn" and a[2] == old_id
            }
            for atom in list(ticket["add"]):
                if atom[0] == "Proposal" and atom[2] == BASE:
                    base = json.loads(atom[4])
                    if old_id in base["binding"]["dependencies"]:
                        ticket["add"].append(
                            [
                                "Work",
                                base["occurrence"],
                                base["source_version"],
                                OP,
                                pipeline.operation_contract,
                                int(
                                    identity(
                                        "projection-recovery", eid, base["occurrence"]
                                    ).split(":")[1][:12],
                                    16,
                                ),
                            ]
                        )
                if (
                    atom[0] == "Proposal"
                    and atom[2] == BINDING
                    and old_id in json.loads(atom[4])["dependencies"]
                ):
                    affected.add(atom[1])
            ticket["add"] = [
                a for a in ticket["add"] if not (a[0] == "Active" and a[1] in affected)
            ]
        else:
            ticket["absent"].append(no_current(EPOCH, oid))
    restored = {canonical(a) for a in ticket["add"]}
    ticket["remove"] = [a for a in ticket["remove"] if canonical(a) not in restored]
    return ticket
