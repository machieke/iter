"""Lossless native answer pages and a consumer that uses only delivered pages.

Pages are stateless: every read is a native snapshot under the owner's mutex.
A semantic digest plus owner epoch rejects changes and restart, without making
telemetry or other conversations invalidate a cursor. No snapshot archive exists.
"""

import hashlib
import json
from collections import defaultdict
from collections import Counter

from .atomspace import ARITIES, canonical, identity, variable as V

CONTRACT = "native-answers-v16"
MAX_CHARS = 5000
MAX_RECORDS = 8192


def pack_document(view):
    """Lossless string interning, including field names and native identifiers.

    The dictionary is delivered, not a private resolver. A leading '~' escapes
    literals, so arbitrary source text cannot impersonate a dictionary reference.
    """
    counts = Counter()

    def count(value):
        if isinstance(value, str):
            counts[value] += 1
        elif isinstance(value, list):
            for item in value:
                count(item)
        elif isinstance(value, dict):
            for key, item in value.items():
                count(key)
                count(item)

    count(view)
    strings = sorted(
        s for s, n in counts.items() if n > 1 and (len(encoded(s)) - 6) * (n - 1) > 8
    )
    indices = {s: f"~{i}" for i, s in enumerate(strings)}

    def pack(value):
        if isinstance(value, str):
            return indices.get(value, "~" + value if value.startswith("~") else value)
        if isinstance(value, list):
            return [pack(v) for v in value]
        if isinstance(value, dict):
            return {pack(k): pack(v) for k, v in value.items()}
        return value

    return canonical(
        dict(encoding="interned-json-v1", strings=strings, value=pack(view))
    )


def unpack_document(text):
    wire = json.loads(text)
    if wire.get("encoding") != "interned-json-v1":
        raise ValueError("Unknown answer wire encoding")
    strings = wire["strings"]

    def unpack(value):
        if isinstance(value, str) and value.startswith("~"):
            if value.startswith("~~"):
                return value[1:]
            if not value[1:].isdigit():
                raise ValueError("Invalid interned string")
            return strings[int(value[1:])]
        if isinstance(value, list):
            return [unpack(v) for v in value]
        if isinstance(value, dict):
            return {unpack(k): unpack(v) for k, v in value.items()}
        return value

    return unpack(wire["value"])


def encoded(value):
    # This is also the exact serialization used by the semantic_atoms tool.
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _query(space, pattern, template=None, limit=MAX_RECORDS):
    rows = space.query(pattern, template, limit=limit)
    if len(rows) == limit:
        raise ValueError("ANSWER_CAPACITY: native query reached its explicit bound")
    return rows


def _scope(options):
    allowed = {
        "conversation_id",
        "message_id",
        "event_ids",
        "predicates",
        "mode",
        "cursor",
        "verify",
        "page_cost",
    }
    if set(options) - allowed:
        raise ValueError("ANSWER_SCOPE: unknown option")
    result = dict(
        context=options["conversation_id"],
        mode=options.get("mode", "current"),
        message=options.get("message_id"),
        events=sorted(set(options.get("event_ids", []))),
        predicates=sorted(set(options.get("predicates", []))),
    )
    if result["mode"] not in {"current", "history", "hypotheses"}:
        raise ValueError("ANSWER_SCOPE: unknown mode")
    if len(canonical(result)) > 2048:
        raise ValueError("ANSWER_SCOPE: scope bound exceeded")
    return result


def native_view(space, scope):
    """Called under AtomSpace.mutex; every input is an actual native query."""
    context = scope["context"]
    message_pattern = ["Message", V("m"), context, *[V("m" + str(i)) for i in range(4)]]
    messages = {m[1]: m for m in _query(space, message_pattern, limit=257)}

    def owned(head, position):
        atom = [head, *[V(head + str(i)) for i in range(ARITIES[head])]]
        atom[position] = V("m")
        return _query(space, [",", message_pattern, atom], atom)

    occurrences = {o[1]: o for o in owned("Occurrence", 2)}
    registration = dict(
        _query(
            space,
            [
                ",",
                message_pattern,
                ["Occurrence", V("o"), V("m"), V("parts"), V("text"), V("kinds")],
                ["Proposal", V("p"), "REGISTRATION", V("o"), V("meta"), "SOURCE_ONLY"],
            ],
            [V("o"), V("meta")],
        )
    )
    events = {e[1]: e for e in owned("Event", 2)}
    propositions = {p[1]: p for p in owned("Proposition", 2)}
    assertions = {a[1]: a for a in owned("Assertion", 2)}
    evidence = {e[1]: e for e in owned("Evidence", 2)}
    supports = owned("Support", 3)
    # Query activity with the contextual supports, rather than a bounded global scan.
    active = set(
        _query(
            space,
            [
                ",",
                message_pattern,
                ["Support", V("e"), V("a"), V("m"), V("g"), V("k")],
                ["Active", V("e")],
            ],
            V("e"),
        )
    )
    proposals = owned("Proposal", 3)
    active_proposals = set(
        _query(
            space,
            [
                ",",
                message_pattern,
                ["Proposal", V("p"), V("kind"), V("m"), V("payload"), V("status")],
                ["Active", V("p")],
            ],
            V("p"),
        )
    )
    references = owned("Reference", 4)
    hypotheses = owned("Hypothesis", 6)
    profile_rows = _query(
        space,
        [
            ",",
            [
                "Proposal",
                V("p"),
                "EXECUTED_PROFILE",
                "runtime",
                V("v"),
                "OPERATIONAL_NOT_SUPPORT",
            ],
            ["Active", V("p")],
        ],
        [V("p"), V("v")],
        limit=3,
    )
    if len(profile_rows) != 1:
        raise ValueError("ANSWER_PROFILE: exactly one active profile required")
    profile, effective = profile_rows[0][0], json.loads(profile_rows[0][1])
    contracts, versions, contextual, frames = {}, {}, defaultdict(list), {}
    active_versions = set(
        _query(
            space,
            [
                ",",
                message_pattern,
                [
                    "Proposal",
                    V("v"),
                    "EVIDENCE_VERSION",
                    V("m"),
                    V("origin"),
                    "ACTIVE_INPUT",
                ],
                ["Active", V("v")],
            ],
            V("v"),
        )
    )
    active_dependencies = set(active_versions)
    if effective.get("contracts", {}).get("reference") == "native-reference-v19":
        # Interpretation epochs are operational dependencies, never observations.
        epochs = _query(
            space,
            [
                ",",
                message_pattern,
                ["Occurrence", V("o"), V("m"), V("parts"), V("text"), V("kinds")],
                [
                    "Proposal",
                    V("e"),
                    "REFERENCE_EPOCH_V19",
                    V("o"),
                    V("data"),
                    "OPERATIONAL_NOT_SUPPORT",
                ],
                ["Active", V("e")],
            ],
            [V("e"), V("data")],
        )
        for eid, raw in epochs:
            data = json.loads(raw)
            if data["profile"] == profile and data["source_version"] in active_versions:
                active_dependencies.add(eid)
    for p in proposals:
        if p[2] == "EVENT_ROLE_CONTRACT_V16":
            item = json.loads(p[4])
            if item["source_version"] in active_versions or scope["mode"] != "current":
                contracts[item["event"]] = item
        elif p[2] == "SOURCE_PROFILE":
            # Only the native active source version is admitted below.
            if p[4][0] in active_versions or scope["mode"] != "current":
                versions.setdefault(p[3], []).append(p[4])
        elif p[2] in {"CONTEXTUAL_BINDING_V16", "CONTEXTUAL_BINDING_V17"}:
            item = json.loads(p[4])
            if (
                p[1] in active_proposals
                and all(v in active_dependencies for v in item["dependencies"])
            ) or scope["mode"] != "current":
                contextual[item["occurrence"]].append(item)
        elif p[2] == "EVENT_FRAME":
            frames[p[4][0]] = p[4]
    by_ref = defaultdict(list)
    for r in references:
        if r[1] in occurrences:
            by_ref[r[2]].append(r)
    records = {}

    def put(kind, value, rid=None):
        rid = rid or identity(kind, value)
        record = dict(kind=kind, value=value)
        if rid in records and records[rid] != record:
            raise ValueError("ANSWER_ID_CONFLICT")
        records[rid] = record
        return rid

    def occurrence_id(oid):
        o = occurrences.get(oid)
        if o is None:
            return put("missing_occurrence", dict(id=oid, status="UNAVAILABLE"))
        m = messages[o[2]]
        return put(
            "occurrence",
            dict(
                id=oid,
                message=o[2],
                components=o[3],
                surface=[m[5][a:b] for a, b in o[3]],
                kinds=registration.get(oid, [None, None, o[5]])[2],
            ),
            oid,
        )

    def source(mid):
        m = messages[mid]
        history = versions.get(mid, [])
        # Source profile records retain version and effective profile identity.
        return put(
            "source",
            dict(
                message=mid,
                context=m[2],
                source=m[3],
                timestamp=m[4],
                versions=history,
                status="SOURCE_QUALIFIED_INTERPRETATION",
            ),
            identity("answer-source", mid),
        )

    grouped = defaultdict(list)
    for s in supports:
        if scope["mode"] == "current" and s[1] not in active:
            continue
        grouped[s[2]].append(s)
    answer_ids = []
    for aid, support in sorted(grouped.items()):
        a = assertions.get(aid)
        if not a or a[3] not in propositions:
            raise ValueError("ANSWER_DANGLING_SUPPORT")
        expr = propositions[a[3]][3]
        args = {arg[1]: arg[2] for arg in expr[2:]}
        event = args.get("event")
        if (
            scope["message"]
            and a[2] != scope["message"]
            or scope["events"]
            and event not in scope["events"]
            or scope["predicates"]
            and expr[1] not in scope["predicates"]
        ):
            continue
        schema = contracts.get(
            event,
            dict(
                contract="legacy-v15",
                schema="UNDECLARED",
                required=[],
                mapping={},
                original_roles=[],
            ),
        )
        schema_id = put("role_contract", schema)
        bindings, missing, unresolved = [], [], []
        for name, value in args.items():
            if name == "event":
                continue
            values = (
                value[1:]
                if isinstance(value, list) and value[:1] == ["Participants"]
                else [value]
            )
            for position, participant in enumerate(values):
                refs = (
                    by_ref.get(participant, []) if isinstance(participant, str) else []
                )
                frame = frames.get(event)
                origin_message = events.get(event, [None, None, a[2]])[2]
                if frame:
                    indices = {
                        head
                        for original, head in frame[4]
                        if schema.get("mapping", {}).get(original, original) == name
                    }
                    refs = [
                        r
                        for r in refs
                        if r[4] == origin_message
                        and registration.get(r[1], [None])[0] in indices
                    ]
                # Preserve all distinct occurrence/provenance links, shared once in the table.
                links = [
                    put(
                        "reference",
                        dict(
                            occurrence=occurrence_id(r[1]),
                            participant=r[2],
                            binding=r[3],
                            message=r[4],
                        ),
                    )
                    for r in sorted(refs, key=canonical)
                ]
                pronouns = sorted(
                    {
                        r[1]
                        for r in refs
                        if "PRON"
                        in registration.get(r[1], [None, None, occurrences[r[1]][5]])[2]
                    }
                )
                binding_state = "LOCAL_PARTICIPANT"
                details = []
                for oid in pronouns:
                    available = [
                        d
                        for d in contextual.get(oid, [])
                        if d.get("clarification_message", a[2]) == a[2]
                        and (
                            not d.get("clarification_message")
                            or d["clarification_message"] == a[2]
                        )
                    ]
                    detail = available[-1] if available else None
                    if detail:
                        if detail.get("contract") == "contextual-revision-v17":
                            detail = dict(
                                detail,
                                support_paths=[
                                    dict(
                                        path,
                                        active=all(
                                            v in active_versions
                                            for v in path["dependencies"]
                                        ),
                                    )
                                    for path in detail.get("support_paths", [])
                                ],
                            )
                        for linked in [
                            detail["occurrence"],
                            *detail["candidates"],
                            *[r["occurrence"] for r in detail.get("retrieved", [])],
                        ]:
                            occurrence_id(linked)
                            if linked in occurrences:
                                source(occurrences[linked][2])
                        details.append(put("contextual_binding", detail))
                    if (
                        not detail
                        or detail["status"] != "SUPPORTED_CONTEXTUAL_REFERENCE"
                    ):
                        binding_state = "UNRESOLVED_REFERENCE"
                    elif binding_state != "UNRESOLVED_REFERENCE":
                        binding_state = "SUPPORTED_CONTEXTUAL_REFERENCE"
                if participant == "UNKNOWN":
                    binding_state = "MISSING_PARTICIPANT"
                    if name in schema.get("required", []):
                        missing.append(name)
                if binding_state in {"MISSING_PARTICIPANT", "UNRESOLVED_REFERENCE"}:
                    unresolved.append([name, position, binding_state])
                alternatives = [
                    put("identity_alternative", h)
                    for h in hypotheses
                    if h[2] in {r[1] for r in refs} and h[6] == a[2]
                ]
                bindings.append(
                    put(
                        "binding",
                        dict(
                            role=name,
                            participant=participant,
                            position=position,
                            references=links,
                            status=binding_state,
                            contextual_details=details,
                            alternatives=alternatives,
                        ),
                    )
                )
        support_ids = []
        for s in sorted(support, key=canonical):
            ev = evidence.get(s[1])
            support_ids.append(
                put(
                    "evidence",
                    dict(
                        support=s,
                        occurrence=occurrence_id(ev[3]) if ev else None,
                        active=s[1] in active,
                    ),
                    s[1],
                )
            )
        value = dict(
            event=event,
            assertion=aid,
            proposition=a[3],
            predicate=expr[1],
            source=source(a[2]),
            message=a[2],
            role_contract=schema_id,
            bindings=bindings,
            speaker=a[4],
            polarity=a[5],
            modality=a[6],
            time=a[7],
            attribution=a[8],
            quotation=a[9],
            evidence=support_ids,
            current=all(s[1] in active for s in support),
            missing_required=sorted(set(missing)),
            unresolved=unresolved,
            schema_status=schema["schema"],
            resolution="UNRESOLVED"
            if unresolved
            else "SOURCE_QUALIFIED_INTERPRETATION",
        )
        answer_ids.append(put("answer", value, aid))
    if scope["mode"] == "hypotheses":
        records = {}
        answer_ids = [
            put("hypothesis_history", p)
            for p in proposals
            if p[2] in {"ROLE_ASSIGNMENTS_V15", "ROLE_EVIDENCE", "JOINT_ASSIGNMENT"}
        ]
        answer_ids.extend(put("identity_hypothesis_history", h) for h in hypotheses)
    manifest = dict(
        contract=CONTRACT,
        scope=scope,
        profile=profile,
        profile_contracts=effective.get("contracts", {}),
        answers=sorted(answer_ids),
        required_records=sorted(records),
        completion="ALL_RECORDS_AND_CURRENT_SNAPSHOT_VERIFICATION",
        support="NATIVE_SOURCE_QUALIFIED_NOT_CALIBRATED",
    )
    if effective.get("contracts", {}).get("revision") == "contextual-revision-v17":
        from .contextual_revision import (
            revision_work,
            records as revision_records,
            BASE,
        )

        pending = revision_work(space, scope["context"])
        bases = revision_records(space, BASE)
        manifest["revision_contract"] = "contextual-revision-v17"
        manifest["pending_revisions"] = [
            put(
                "pending_revision",
                dict(
                    message=mid,
                    work=work,
                    observations=[d for _, d in bases if d["occurrence"] == work[1]],
                ),
            )
            for mid, work in pending
            if not scope["message"] or mid == scope["message"]
        ]
        manifest["semantic_complete"] = not manifest["pending_revisions"]
        manifest["required_records"] = sorted(records)
    return {"manifest": manifest, "records": records}


def page(space, options):
    import uuid

    with space.mutex:
        scope = _scope(options)
        view = native_view(space, scope)
        if not hasattr(space, "answer_epoch"):
            space.answer_epoch = uuid.uuid4().hex
        snap = hashlib.sha256(
            canonical([scope, space.answer_epoch, view]).encode()
        ).hexdigest()
        cursor = options.get("cursor")
        offset = 0
        if cursor:
            if not isinstance(cursor, str) or len(cursor) > 160:
                return dict(contract=CONTRACT, status="INVALID_CURSOR", complete=False)
            parts = cursor.split(":")
            if len(parts) != 2 or parts[0] != snap or not parts[1].isdigit():
                return dict(contract=CONTRACT, status="STALE_CURSOR", complete=False)
            offset = int(parts[1])
        document = pack_document(view)
        if options.get("verify"):
            verified = bool(cursor) and offset == len(document)
            return dict(
                contract=CONTRACT,
                status="CURRENT" if verified else "INVALID_CURSOR",
                snapshot=snap,
                complete=verified,
            )
        # A canonical document with stable record IDs is losslessly segmented.
        # Position/length reconstruct large participant collections and records.
        if offset > len(document):
            return dict(contract=CONTRACT, status="INVALID_CURSOR", complete=False)

        def envelope(end, position=offset, cost=None):
            value = dict(
                contract=CONTRACT,
                status="PAGE",
                snapshot=snap,
                offset=position,
                total_chars=len(document),
                fragment=document[position:end],
                next_cursor=f"{snap}:{end}" if end < len(document) else None,
                verification_cursor=f"{snap}:{end}" if end == len(document) else None,
                complete=end == len(document),
                current_at_read=True,
            )
            if cost is not None:
                value["page_cost"] = cost
            return value

        if options.get("page_cost"):
            # The fixed four-digit reservation makes subsequent segmentation
            # identical without guessing payload/5000 or caching native state.
            placeholder = dict(version=18, remaining=9999, bounded=True, verification=1)
            positions = []
            position = offset
            for _ in range(64):
                lo, hi = position, min(len(document), position + MAX_CHARS)
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if len(encoded(envelope(mid, position, placeholder))) <= MAX_CHARS:
                        lo = mid
                    else:
                        hi = mid - 1
                if lo == position and position < len(document):
                    return dict(
                        contract=CONTRACT, status="OVERSIZED_ENVELOPE", complete=False
                    )
                positions.append(lo)
                position = lo
                if position == len(document):
                    break
            bounded = position == len(document)
            cost = dict(
                version=18,
                remaining=len(positions) - 1 if bounded else None,
                bounded=bounded,
                verification=1,
            )
            result = envelope(positions[0], cost=cost)
            assert len(encoded(result)) <= MAX_CHARS
            return result

        lo, hi = offset, min(len(document), offset + MAX_CHARS)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if len(encoded(envelope(mid))) <= MAX_CHARS:
                lo = mid
            else:
                hi = mid - 1
        result = envelope(lo)
        if lo == offset and offset < len(document):
            return dict(contract=CONTRACT, status="OVERSIZED_ENVELOPE", complete=False)
        assert len(encoded(result)) <= MAX_CHARS
        return result


class AnswerConsumer:
    """Finite-budget callers feed actual JSON tool messages; no native access."""

    def __init__(self):
        self.snapshot = None
        self.fragments = []
        self.offset = 0
        self.total = None
        self.done = False
        self.current = False
        self.calls = 0
        self.characters = 0
        self.next_cursor = None
        self.verification_cursor = None
        self.pages_remaining = None
        self.semantic_complete = False

    def accept(self, text):
        self.calls += 1
        self.characters += len(text)
        if len(text) > MAX_CHARS:
            raise ValueError("Oversized actual tool envelope")
        value = json.loads(text)
        if value.get("contract") != CONTRACT:
            raise ValueError("Incompatible answer contract")
        if value.get("status") == "STALE_CURSOR":
            self.done = self.current = False
            return "STALE_CURSOR"
        if value.get("status") == "CURRENT":
            if (
                not self.done
                or not value.get("complete")
                or value["snapshot"] != self.snapshot
            ):
                raise ValueError("Unmatched freshness receipt")
            self.current = True
            self.semantic_complete = value.get("semantic_complete", True)
            return "CURRENT"
        if value.get("status") != "PAGE" or value.get("contract") != CONTRACT:
            raise ValueError("Incomplete/error tool response")
        if self.snapshot is not None and value["snapshot"] != self.snapshot:
            raise ValueError("Mixed semantic snapshots")
        if value["offset"] != self.offset or self.done:
            raise ValueError("Missing, repeated or out-of-order page")
        if self.total is not None and value["total_chars"] != self.total:
            raise ValueError("Changed snapshot length")
        self.snapshot = value["snapshot"]
        self.total = value["total_chars"]
        cost = value.get("page_cost")
        if cost is not None:
            if cost.get("version") != 18 or cost.get("verification") != 1:
                raise ValueError("Unknown page-cost contract")
            remaining = cost.get("remaining")
            if type(cost.get("bounded")) is not bool or (
                not cost["bounded"] and remaining is not None
            ):
                raise ValueError("Invalid unknown page-cost state")
            if cost.get("bounded") and (
                type(remaining) is not int or remaining < 0 or remaining > 63
            ):
                raise ValueError("Invalid page-cost bound")
            if cost["bounded"] and (remaining == 0) != bool(value["complete"]):
                raise ValueError("Page cost disagrees with completion")
            if (
                self.pages_remaining is not None
                and remaining != self.pages_remaining - 1
            ):
                raise ValueError("Changed remaining page count")
            self.pages_remaining = remaining if cost.get("bounded") else None
        fragment = value["fragment"]
        self.fragments.append(fragment)
        self.offset += len(fragment)
        self.done = bool(value["complete"])
        if self.done != (self.offset == self.total) or not fragment and not self.done:
            raise ValueError("False or nonadvancing completion")
        self.next_cursor = value["next_cursor"]
        self.verification_cursor = value.get("verification_cursor")
        if not self.done and not self.next_cursor:
            raise ValueError("Missing continuation")
        return "COMPLETE_PAGES" if self.done else "CONTINUE"

    def result(self, require_current=True):
        if not self.done or require_current and not self.current:
            raise ValueError("Incomplete or unverified current answer")
        document = unpack_document("".join(self.fragments))
        if set(document["manifest"]["required_records"]) != set(document["records"]):
            raise ValueError("Missing required native detail")
        return document
