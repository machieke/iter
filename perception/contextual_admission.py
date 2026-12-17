"""Opt-in bounded coordinated-subject inventory policy, without identity union."""

import re
from itertools import islice

from .atomspace import canonical, identity, variable as V

CONTRACT = "coordinated-referents-v18"
ANCESTRY_LIMIT = 32
EXTRACTION_POLICY = "registered-single-token-compatible-subject/conj-comma-list-v18-r2"


def compatible(token, pronoun):
    human = token.ent_type_ == "PERSON" or token.pos_ == "PROPN"
    return (
        human
        if pronoun in {"she", "her", "he", "him"}
        else not human
        if pronoun in {"it", "its"}
        else "Plur" in token.morph.get("Number")
    )


def subject(token, pronoun):
    """Follow only conjunction edges and one audited comma-list parser form.

    Every node must remain compatible and in the same sentence/quotation domain.
    Only an embedded comma-list apposition with conjunction on both sides is
    admitted; ordinary apposition, object and reporting-clause edges are excluded.
    The Boolean second result means that this bounded ancestry scan finished.
    """
    current, visited = token, set()
    domain = token.doc.text[: token.idx].count('"')
    for edges in range(ANCESTRY_LIMIT + 1):
        if current.i in visited:
            return False, False
        visited.add(current.i)
        if (
            current.sent.start != token.sent.start
            or current.doc.text[: current.idx].count('"') != domain
            or not compatible(current, pronoun)
        ):
            return False, True
        if current.dep_ in {"nsubj", "nsubjpass"}:
            return True, True
        head = current.head
        if head.i == current.i:
            return False, True
        bridge = False
        embedded_list = False
        if current.dep_ == "appos" and head.dep_ == "conj":
            children = list(islice(current.children, ANCESTRY_LIMIT + 1))
            if len(children) > ANCESTRY_LIMIT:
                return False, False
            embedded_list = any(
                c.dep_ == "conj"
                and compatible(c, pronoun)
                and c.sent.start == token.sent.start
                and c.doc.text[: c.idx].count('"') == domain
                for c in children
            )
        if (
            current.dep_ == "npadvmod" or embedded_list
        ) and current.pos_ == head.pos_ == "PROPN":
            left, right = sorted((current, head), key=lambda t: t.idx)
            separator = token.doc.text[left.idx + len(left.text) : right.idx]
            bridge = bool(re.fullmatch(r"\s*,\s*(?:(?:and|or)\s+)?", separator))
        if current.dep_ != "conj" and not bridge:
            return False, True
        if edges == ANCESTRY_LIMIT:
            return False, False
        current = head
    raise AssertionError("bounded ancestry")


def inventory_arrival(pipeline, message, ticket):
    """Atomically invalidate prior inventories when this source gains Support.

    The once-per-source-version marker and all scheduled Work are native atoms.
    Registration alone is insufficient: the first successful support publication
    must make newly applicable evidence visible before recovery can run.
    """
    from .contextual_revision import BASE, active, records, schedule

    if ticket["operation"] != "compose" or not any(
        a[0] == "Support" for a in ticket["add"]
    ):
        return ticket
    version = pipeline.version(message.message_id)
    marker = identity(CONTRACT, "inventory-source-visible", version)
    if pipeline.space.query(["Proposal", marker, V("k"), V("m"), V("d"), V("s")]):
        return ticket
    doc = pipeline.extractor.parse(message)
    rows = pipeline.rows(message.message_id)
    exact = [
        doc[r["head"]]
        for r in rows
        if r["head"] is not None
        and r["components"]
        == [[doc[r["head"]].idx, doc[r["head"]].idx + len(doc[r["head"]].text)]]
        and doc[r["head"]].pos_ != "PRON"
    ]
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
    if len(messages) >= 257:
        raise ValueError("INVENTORY_CAPACITY: source scan exceeds 256")
    alive = active(pipeline.space)
    targets = set()
    bases = records(pipeline.space, BASE)
    if len(bases) >= 1024:
        raise ValueError("INVENTORY_CAPACITY: original interpretation scan truncated")
    for _, base in bases:
        mid = base["assertion"][2]
        if (
            mid == message.message_id
            or mid not in messages
            or messages[mid][4] < message.timestamp
            or base["source_version"] not in alive
        ):
            continue
        occurrences = pipeline.space.query(
            ["Occurrence", base["occurrence"], mid, V("span"), V("text"), V("k")],
            V("text"),
            limit=2,
        )
        if len(occurrences) != 1:
            raise ValueError("INVENTORY_OCCURRENCE: nonunique observed pronoun")
        pronoun = occurrences[0].casefold()
        # A truncated ancestry can affect completeness even without admission.
        if any((lambda r: r[0] or not r[1])(subject(t, pronoun)) for t in exact):
            targets.add(base["occurrence"])
    if len(targets) > 256:
        raise ValueError("INVENTORY_CAPACITY: affected occurrences exceed 256")
    additions, removals = [], []
    for oid in sorted(targets):
        adds, removes = schedule(pipeline, oid, [CONTRACT, version], retire=True)
        additions.extend(adds)
        removals.extend(removes)
        ticket["require"].extend(["Active", w[2]] for w in adds if w[0] == "Work")
    # Registration can precede semantic eligibility. Advance the same native
    # context guard when first Support becomes visible, including when a prior
    # interpretation is prepared but has not yet published its BASE record.
    prior_context = pipeline.context_version(message.conversation_id)
    context_revision = identity(
        "context-inventory-v18", message.conversation_id, version, prior_context
    )
    additions.extend(
        [
            [
                "Proposal",
                context_revision,
                "CONTEXT_VERSION",
                message.conversation_id,
                ["INVENTORY_SOURCE_VISIBLE", version],
                "ACTIVE_INPUT",
            ],
            ["Active", context_revision],
        ]
    )
    removals.append(["Active", prior_context])
    ticket["require"].append(["Active", prior_context])
    additions.append(
        [
            "Proposal",
            marker,
            "INVENTORY_SOURCE_V18",
            message.message_id,
            canonical(dict(source_version=version, affected=sorted(targets))),
            "OPERATIONAL_NOT_SUPPORT",
        ]
    )
    ticket["add"].extend(additions)
    ticket["remove"].extend(removals)
    ticket["absent"].append(additions[-1])
    return ticket
