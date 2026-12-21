"""One bounded composition treatment, with two independently gated mechanisms."""

import copy
import re

from .atomspace import canonical, identity, variable as V
from .composition import event_frames

CONTRACT = "composition-binding-v16"


def shared_frames(doc, frames):
    """Right-node sharing only in the audited repair/inspect coordination."""
    frames = copy.deepcopy(frames)
    by_trigger = {f["trigger"]: f for f in frames}
    for token in doc:
        if (
            token.dep_ != "conj"
            or token.head.i not in by_trigger
            or token.i not in by_trigger
        ):
            continue
        left, right = by_trigger[token.head.i], by_trigger[token.i]
        if any(f["kind"] not in {"repair", "inspect"} for f in (left, right)):
            continue
        if left["form"] != right["form"] or left["form"] not in {"VERBAL", "PASSIVE"}:
            continue
        if any(c.dep_ in {"nsubj", "nsubjpass", "csubj"} for c in token.children):
            continue
        # A quotation or reporting clause boundary cannot license sharing.
        if doc.text[: token.idx].count('"') != doc.text[: token.head.idx].count('"'):
            continue
        if any(t.dep_ in {"ccomp", "xcomp"} for t in (token, token.head)):
            continue
        name = "agent" if left["form"] == "PASSIVE" else "patient"
        existing = [(n, h) for n, h in left["roles"] if n == name]
        shared = [(n, h) for n, h in right["roles"] if n == name]
        if not existing and shared:
            left["roles"].extend(shared)
            left["extra"]["sharing_v16"] = dict(
                rule=CONTRACT,
                construction="RIGHT_NODE_COORDINATION",
                donor=token.i,
                recipient=token.head.i,
                roles=shared,
            )
    return frames


def frames_for_pipeline(pipeline, doc):
    frames, counts = event_frames(doc)
    frames = shared_frames(doc, frames)
    return [
        f
        for f in frames
        if pipeline._composition_trigger is None
        or f["trigger"] == pipeline._composition_trigger
    ], counts


def reference(pipeline, message, doc, token, best, original):
    """Keep a native selected interpretation, else one unambiguous local rule.

    No gender inference or proximity-only choice: the fallback requires exactly
    one compatible, observed non-pronominal subject in the same source/context.
    Candidate bound/order and abstention are fixed, not learned thresholds.
    """
    pronoun = token.lower_ in {"she", "her", "he", "him", "it", "its", "they", "them"}
    if not pronoun:
        return original, [], []
    speaker = identity("speaker", message.conversation_id, message.source_id)
    scope = pipeline._scope(message, token, {}, speaker)
    blocked = scope[4:] != ("DIRECT", "UNQUOTED") or bool(
        re.search(r"\b(another|different|not the same)\b", token.sent.text, re.I)
    )
    scope_blocked = blocked
    rows = pipeline.rows(message.message_id)
    exact = [
        r for r in rows if r["components"] == [[token.idx, token.idx + len(token.text)]]
    ]
    oid = exact[0]["id"] if exact else best["id"]
    versions = {message.message_id: pipeline.version(message.message_id)}
    candidates = []
    rejected = []
    admission18 = getattr(pipeline, "contracts18", False)
    ancestry_complete = True
    messages = pipeline.space.query(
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
    if len(messages) == 257:
        blocked = True
    for m in sorted(messages, key=lambda a: (a[4], a[6], a[1])):
        if m[4] > message.timestamp:
            continue
        if m[1] == message.message_id:
            prior_doc, prior_rows = doc, rows
        else:
            from .contracts import Message

            prior_doc = pipeline.extractor.parse(
                Message(m[1], "native", m[3], m[4], m[5], m[2])
            )
            prior_rows = pipeline.rows(m[1])
        try:
            version = pipeline.version(m[1])
        except ValueError:
            continue
        # Withdrawn/cancelled sources have no active semantic support.
        if m[1] != message.message_id and not pipeline.space.query(
            [
                ",",
                ["Support", V("e"), V("a"), m[1], V("g"), V("k")],
                ["Active", V("e")],
            ],
            limit=256 if getattr(pipeline, "contracts17", False) else 1,
        ):
            continue
        versions[m[1]] = version
        for r in (
            sorted(prior_rows, key=lambda r: (r["components"], r["id"]))
            if admission18
            else prior_rows
        ):
            if r["head"] is None:
                continue
            t = prior_doc[r["head"]]
            if r["components"] != [[t.idx, t.idx + len(t.text)]] or t.pos_ == "PRON":
                continue
            if m[1] == message.message_id and t.idx >= token.idx:
                continue
            subject = t.dep_ in {"nsubj", "nsubjpass"} or (
                t.dep_ == "conj" and t.head.dep_ in {"nsubj", "nsubjpass"}
            )
            human = t.ent_type_ == "PERSON" or t.pos_ == "PROPN"
            compatible = (
                human
                if token.lower_ in {"she", "her", "he", "him"}
                else not human
                if token.lower_ in {"it", "its"}
                else "Plur" in t.morph.get("Number")
            )
            if admission18:
                from .contextual_admission import subject as coordinated_subject

                subject, complete = coordinated_subject(t, token.lower_)
                ancestry_complete &= complete
                if not complete:
                    blocked = True
                if not subject or not compatible:
                    if t.pos_ in {"PROPN", "NOUN"}:
                        rejected.append(
                            dict(
                                occurrence=r["id"],
                                source_version=version,
                                reason="ANCESTRY_INCOMPLETE"
                                if not complete
                                else "INCOMPATIBLE_REFERENCE_CLASS"
                                if not compatible
                                else "NOT_SUBJECT",
                            )
                        )
                    continue
            elif not subject or not compatible:
                continue
            if m[5][: t.idx].count('"') % 2:
                rejected.append(
                    dict(
                        occurrence=r["id"],
                        source_version=version,
                        reason="QUOTED_CANDIDATE",
                    )
                )
                continue
            candidates.append((r, m[1], version))
    candidates = list({r[0]["id"]: r for r in candidates}.values())
    eligible_total = len(candidates)
    over_bound = eligible_total > 16
    candidates = candidates[-16:]
    selected, reason = None, "AMBIGUOUS_OR_UNSUPPORTED"
    bindings = pipeline.space.query(
        [
            "Proposal",
            V("p"),
            "IDENTITY_BINDING",
            oid,
            [versions[message.message_id], V("selected"), V("own")],
            "REVERSIBLE_NO_UNION",
        ],
        V("selected"),
        limit=17,
    )
    supported = [c for c in candidates if c[0]["id"] in bindings]
    if not blocked and not over_bound:
        if len(supported) == 1:
            selected, reason = supported[0], "PRESERVED_NATIVE_BINDING"
        elif len(candidates) == 1:
            selected, reason = candidates[0], "UNIQUE_COMPATIBLE_OBSERVED_SUBJECT"
    dependency_versions = [versions[message.message_id]]
    ref = original
    links = []
    native_resolution = None
    if selected:
        antecedent, mid, version = selected
        dependency_versions.append(version)
        if getattr(pipeline, "contracts19", False):
            from .native_reference import resolve

            native_resolution = resolve(pipeline, antecedent["id"], version, message)
            pipeline._reference_guards.extend(native_resolution["guards"])
            dependency_versions.extend(native_resolution["dependencies"])
            if native_resolution["referent"] is None:
                selected = None
                reason = "NATIVE_REFERENCE_" + native_resolution["status"]
            else:
                ref = native_resolution["referent"]
        else:
            references = pipeline.space.query(
                ["Reference", antecedent["id"], V("r"), "ROLE_HEAD_ONLY", mid],
                V("r"),
                limit=17,
            )
            ref = (
                references[0]
                if len(set(references)) == 1
                else identity("local-referent", antecedent["id"])
            )
        if selected:
            links.extend(
                [
                    [
                        "Referent",
                        ref,
                        message.conversation_id,
                        antecedent["id"],
                        "PROVISIONAL_NIL",
                    ],
                    [
                        "Reference",
                        antecedent["id"],
                        ref,
                        "CONTEXTUAL_ANTECEDENT_V16",
                        mid,
                    ],
                ]
            )
    detail = dict(
        contract=CONTRACT,
        occurrence=oid,
        original_participant=original,
        participant=ref,
        status="SUPPORTED_CONTEXTUAL_REFERENCE" if selected else "UNRESOLVED_REFERENCE",
        reason=reason,
        candidates=[c[0]["id"] for c in candidates],
        antecedent=selected[0]["id"] if selected else None,
        dependencies=sorted(set(dependency_versions)),
        source_version=versions[message.message_id],
        profile=pipeline.profile["id"],
        permanent_union=False,
    )
    if getattr(pipeline, "contracts17", False):
        # Alternatives depend on their admitted sources even while unresolved.
        # Withdrawal schedules a new interpretation; the observation remains history.
        dependency_versions = sorted(
            set(dependency_versions) | {c[2] for c in candidates}
        )
        if admission18:
            dependency_versions = sorted(
                set(dependency_versions) | set(versions.values())
            )
        detail["dependencies"] = dependency_versions
        detail.update(
            contract="contextual-revision-v17",
            eligible=[] if blocked else detail["candidates"],
            retrieved=[
                dict(
                    occurrence=c[0]["id"],
                    source_version=c[2],
                    reason="REFERENCE_SCOPE_BLOCKED" if blocked else "ELIGIBLE",
                )
                for c in candidates
            ]
            + rejected[-16:],
            admission_complete=not over_bound and len(messages) < 257,
            candidate_bound=16,
            candidate_bound_scope="eligible compatible subjects; last sixteen in source order",
            excluded_audit_bound=16,
            excluded_audit_complete=len(rejected) <= 16,
            retrieval_scope="Same authenticated source/context; earlier observed non-pronominal compatible subjects",
            conflict=False,
            support_paths=[],
        )
    if admission18:
        from .contextual_admission import CONTRACT as ADMISSION, EXTRACTION_POLICY

        scan_complete = len(messages) < 257 and ancestry_complete
        exclusion_total = len(rejected) + (eligible_total if scope_blocked else 0)
        if scope_blocked:
            rejected.extend(
                dict(
                    occurrence=c[0]["id"],
                    source_version=c[2],
                    reason="REFERENCE_SCOPE_BLOCKED",
                )
                for c in candidates
            )
            detail["eligible"] = []
            detail["retrieved"] = rejected[-16:]
        else:
            detail["eligible"] = detail["candidates"]
            detail["retrieved"] = [
                dict(occurrence=c[0]["id"], source_version=c[2], reason="ELIGIBLE")
                for c in candidates
            ] + rejected[-16:]
        count = 0 if scope_blocked else eligible_total
        overflow = over_bound and not scope_blocked
        detail.update(
            admission_contract=ADMISSION,
            admission_revision=pipeline.profile["effective"]["contracts"][
                "admission_revision"
            ],
            extraction_policy=EXTRACTION_POLICY,
            scan_complete=scan_complete,
            admission_overflow=overflow,
            eligible_count=count if scan_complete else None,
            eligible_lower_bound=count,
            admission_complete=scan_complete and not overflow,
            reference_scope_blocked=scope_blocked,
            semantic_coverage="UNESTABLISHED",
            source_scan_bound=256,
            ancestry_bound=32,
            conjunction_child_bound=32,
            scan_source_versions=sorted(set(versions.values())),
            exclusion_count=exclusion_total,
            excluded_audit_complete=exclusion_total <= 16,
        )
    if native_resolution is not None:
        from .native_reference import public

        detail["reference_contract"] = "native-reference-v19"
        detail["reference_resolution"] = public(native_resolution)
        detail["conflict"] = (
            detail.get("conflict", False) or native_resolution["status"] == "CONFLICT"
        )
    proposal = [
        "Proposal",
        identity(CONTRACT, oid, detail),
        "CONTEXTUAL_BINDING_V17"
        if getattr(pipeline, "contracts17", False)
        else "CONTEXTUAL_BINDING_V16",
        message.message_id,
        canonical(detail),
        "REVERSIBLE_NOT_SUPPORT",
    ]
    return (
        ref,
        [
            proposal,
            ["Active", proposal[1]],
            *[
                ["DependsOn", proposal[1], version]
                for version in sorted(set(dependency_versions))
            ],
            *links,
        ],
        dependency_versions if selected else [],
    )


def clarification(pipeline, message):
    """One explicit, source-scoped metalinguistic construction; no name oracle.

    Only a unique prior active pronoun interpretation and a unique named native
    occurrence can be revised. Target selection and all dependencies are native.
    """
    match = re.fullmatch(
        r'\s*By\s+["\']?(she|he|it|they)["\']?\s*,?\s+I\s+meant\s+([\w -]+)\.\s*',
        message.content,
        re.I,
    )
    if not match:
        return [], [], []
    pronoun, name = (s.casefold().strip() for s in match.groups())
    messages = {
        m[1]: m
        for m in pipeline.space.atoms("Message")
        if m[2] == message.conversation_id
        and m[3] == message.source_id
        and m[1] != message.message_id
        and m[4] <= message.timestamp
    }
    occurrences = {
        o[1]: o for o in pipeline.space.atoms("Occurrence") if o[2] in messages
    }
    active = {a[1] for a in pipeline.space.atoms("Active")}
    import json

    targets = []
    for p in pipeline.space.atoms("Proposal"):
        if (
            p[2] != "CONTEXTUAL_BINDING_V16"
            or p[3] not in messages
            or p[1] not in active
        ):
            continue
        detail = json.loads(p[4])
        o = occurrences.get(detail["occurrence"])
        if (
            o
            and o[4].casefold() == pronoun
            and detail["status"] == "UNRESOLVED_REFERENCE"
            and detail["source_version"] == pipeline.version(o[2])
        ):
            targets.append((p, detail, o))
    if len(targets) != 1:
        return [], [], []
    old_binding, detail, observed = targets[0]
    candidates = [
        occurrences[oid]
        for oid in detail["candidates"]
        if oid in occurrences and occurrences[oid][4].casefold() == name
    ]
    if len(candidates) != 1:
        return [], [], []
    antecedent = candidates[0]
    refs = pipeline.space.query(
        ["Reference", antecedent[1], V("r"), "ROLE_HEAD_ONLY", antecedent[2]],
        V("r"),
        limit=17,
    )
    if len(set(refs)) != 1:
        return [], [], []
    participant = refs[0]
    dependencies = sorted(
        {
            pipeline.version(observed[2]),
            pipeline.version(antecedent[2]),
            pipeline.version(message.message_id),
        }
    )
    revised = dict(
        detail,
        participant=participant,
        antecedent=antecedent[1],
        dependencies=dependencies,
        clarification_message=message.message_id,
        status="SUPPORTED_CONTEXTUAL_REFERENCE",
        reason="EXPLICIT_SOURCE_SCOPED_CLARIFICATION",
    )
    proposal = [
        "Proposal",
        identity(CONTRACT, observed[1], revised),
        "CONTEXTUAL_BINDING_V16",
        observed[2],
        canonical(revised),
        "REVERSIBLE_NOT_SUPPORT",
    ]
    adds = [
        proposal,
        ["Active", proposal[1]],
        ["Reference", observed[1], participant, "ROLE_HEAD_ONLY", observed[2]],
        [
            "Reference",
            observed[1],
            participant,
            "CONTEXTUAL_CLARIFIED_V16",
            observed[2],
        ],
        *[["DependsOn", proposal[1], v] for v in dependencies],
    ]
    removes = [["Active", old_binding[1]]]
    guards = [["Active", old_binding[1]], *[["Active", v] for v in dependencies]]
    changed = False
    supports = {s[1]: s for s in pipeline.space.atoms("Support")}
    for claim in pipeline.current_claims(message.conversation_id):
        old = claim["assertion"]
        if old[2] != observed[2]:
            continue

        def replace(value):
            if isinstance(value, list):
                return [replace(v) for v in value]
            return participant if value == detail["original_participant"] else value

        expr = replace(claim["expression"])
        if expr == claim["expression"]:
            continue
        changed = True
        prop = identity("proposition", message.message_id, expr)
        aid = identity("assertion", prop, old[4:])
        eid = identity("evidence", message.message_id, prop, old[4:])
        # Interpretation revision keeps the original observation group/weight.
        origin = supports[claim["evidence"]]
        adds.extend(
            [
                ["Proposition", prop, message.message_id, expr],
                ["Assertion", aid, message.message_id, prop, *old[4:]],
                ["Evidence", eid, message.message_id, observed[1]],
                [
                    "Support",
                    eid,
                    aid,
                    message.message_id,
                    origin[4],
                    "CONTEXTUAL_REINTERPRETATION_V16",
                ],
                ["Active", eid],
                ["Supersedes", aid, old[1], "EXPLICIT_REFERENCE_CLARIFICATION_V16"],
                *[["DependsOn", eid, v] for v in dependencies],
            ]
        )
        removes.extend(
            [
                ["Active", claim["evidence"]],
                *pipeline.dependent_removals(claim["evidence"]),
            ]
        )
        guards.append(["Active", claim["evidence"]])
    return (adds, removes, guards) if changed else ([], [], [])
