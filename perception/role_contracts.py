"""Audited, deliberately small automatic frame contract; no gold rolesets.

The mapping is an authored implementation contract for the literal repair,
inspect and overheat senses, with its applicability exposed in native state.
It is not a universal PropBank argument conversion or a confidence estimate.
"""

from .atomspace import canonical, identity

CONTRACT = "frame-roles-v16"
ORIGIN = "authored-literal-frame-audit-v1"
FRAMES = {
    "repair": {"external:ARG0": "agent", "external:ARG1": "patient"},
    "inspect": {"external:ARG0": "agent", "external:ARG1": "patient"},
    "overheat": {"external:ARG1": "participant"},
}
REQUIRED = {
    "repair": ["agent", "patient"],
    "inspect": ["agent", "patient"],
    "overheat": ["participant"],
}


def frame_contract(doc, frame):
    lemma = doc[frame["trigger"]].lemma_.casefold()
    known = (
        lemma == frame["kind"]
        and lemma in FRAMES
        and frame["form"] in {"VERBAL", "PASSIVE"}
    )
    mapping = FRAMES[lemma] if known else {}
    return dict(
        contract=CONTRACT,
        origin=ORIGIN,
        applicability="literal lemma; verbal active/passive; semantic ARG labels, not subject position",
        predicate=frame["kind"],
        construction=frame["form"],
        roleset="UNANNOTATED",
        schema="DECLARED_LITERAL_FRAME" if known else "UNMAPPED_SCHEMA",
        mapping=mapping,
        required=REQUIRED[lemma] if known else [],
        requiredness="DECLARED" if known else "UNKNOWN",
        optional="other observed roles; absent adjuncts do not imply missing participants",
        multiplicity="ordered participant collection per role; alternatives separate",
        original_roles=[[name, head] for name, head in frame["roles"]],
        unmapped_external=sorted(
            {
                n
                for n, _ in frame["roles"]
                if n.startswith("external:") and n not in mapping
            }
        ),
        support="INTERPRETIVE_PROVENANCE_NOT_OBSERVATION",
    )


def native_contract(message, event, contract, profile, version):
    return [
        "Proposal",
        identity(CONTRACT, event, profile, version),
        "EVENT_ROLE_CONTRACT_V16",
        message.message_id,
        canonical(dict(contract, event=event, profile=profile, source_version=version)),
        "INTERPRETIVE_NOT_SUPPORT",
    ]
