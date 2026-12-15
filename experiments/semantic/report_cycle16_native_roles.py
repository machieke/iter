import json
from pathlib import Path
from perception.atomspace import AtomSpace
from experiments.semantic.cycle14_runtime import RUNTIME
from experiments.semantic.cycle4_corpus import save
from experiments.semantic.cycle8_corpus import sha

oldroot = Path(".semantic/cycle-15/structured-selected-recovery")
newroot = Path(".semantic/cycle-16/development-pilot-learned")
rows = []
for label, root, mid in [
    ("historical_learned", oldroot, "fixture-direction"),
    ("repaired_learned", newroot, "dev-direction"),
]:
    with AtomSpace(root / "native", RUNTIME) as space:
        atoms = space.atoms()
        props = [a for a in atoms if a[0] == "Proposition" and a[2] == mid]
        frames = [
            a
            for a in atoms
            if a[0] == "Proposal" and a[2] == "EVENT_FRAME" and a[3] == mid
        ]
        contracts = [
            json.loads(a[4])
            for a in atoms
            if a[0] == "Proposal" and a[2] == "EVENT_ROLE_CONTRACT_V16" and a[3] == mid
        ]
        assertion_ids = {
            a[1] for a in atoms if a[0] == "Assertion" and a[3] in {p[1] for p in props}
        }
        event_support = [
            a for a in atoms if a[0] == "Support" and a[2] in assertion_ids
        ]
        role_heads = [[[n, h] for n, h in a[4][4]] for a in frames]
        rows.append(
            dict(
                arm=label,
                roles=[
                    [[a[1], a[2] == "UNKNOWN"] for a in p[3][2:] if a[1] != "event"]
                    for p in props
                ],
                frame_original_role_heads=role_heads,
                native_role_contracts=contracts,
                evidence=len(
                    [
                        a
                        for a in atoms
                        if a[0] == "Evidence" and a[1] in {s[1] for s in event_support}
                    ]
                ),
                support=len(event_support),
            )
        )
assert rows[0]["frame_original_role_heads"] == rows[1]["frame_original_role_heads"]
assert (
    rows[0]["evidence"]
    == rows[1]["evidence"]
    == rows[0]["support"]
    == rows[1]["support"]
    == 1
)
save(
    "docs/semantic-perception/cycle-16-native-role-audit.json",
    dict(
        status="PASS",
        scope="Same authored direction sentence, historical learned versus contract-repaired learned native journals; message IDs differ",
        rows=rows,
        original_role_heads_unchanged=True,
        observations_not_multiplied=True,
        audit_sha256=sha(__file__),
    ),
)
