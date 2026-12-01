"""Explicit authoritative reasoner snapshots with atomic withdrawal of owned evidence."""

import copy

from .contracts import record
from .indexed_ledger import IndexedEvidenceLedger
from .memory import WorkingMemory


def reconcile_reasoner_snapshot(memory, evidence, span_ids, owner, ledger=None):
    if not owner:
        raise ValueError("Reasoner snapshot requires an explicit stable owner")
    spans = set(span_ids)
    items = {}
    for item in evidence:
        value = copy.deepcopy(item)
        if (
            value.span_id not in spans
            or not value.active
            or set(value.likelihoods) != set(memory.candidates.get(value.span_id, []))
        ):
            raise ValueError("Reasoner snapshot has unrelated or incompatible evidence")
        value.provenance["reasoner_snapshot_owner"] = owner
        if value.evidence_id in items:
            raise ValueError("Duplicate reasoner evidence identity")
        old = memory.evidence.get(value.evidence_id)
        if old is not None and record(old) != record(value):
            raise ValueError(
                "Reasoner evidence IDs are immutable; withdrawn support requires a new version"
            )
        items[value.evidence_id] = value
    if isinstance(ledger, IndexedEvidenceLedger):
        possible = {k for span in spans for k in memory.evidence.by_key.get(span, {})}
    else:
        possible = set(memory.evidence)
    owned = {
        k
        for k in possible
        if memory.evidence[k].active
        and memory.evidence[k].span_id in spans
        and memory.evidence[k].provenance.get("reasoner_snapshot_owner") == owner
    }
    if owned == items.keys():
        return dict(replay=True, retired=[], added=[])
    if isinstance(ledger, IndexedEvidenceLedger):
        transaction, work = ledger._transaction(spans, set())
    else:
        transaction = WorkingMemory.restore(copy.deepcopy(memory.snapshot()))
        work = {}
    retired = owned - items.keys()
    added = items.keys() - owned
    for key in sorted(retired):
        transaction.evidence[key].active = False
        transaction.history.append(
            dict(event="reasoner_evidence_withdrawn", id=key, owner=owner)
        )
    for key in sorted(added):
        transaction.evidence[key] = items[key]
        transaction.history.append(
            dict(event="reasoner_evidence_added", id=key, owner=owner)
        )
    affected = {memory.evidence[k].span_id for k in retired} | {
        items[k].span_id for k in added
    }
    for span in sorted(affected):
        transaction._revise(span, "authoritative reasoner snapshot")
    if isinstance(ledger, IndexedEvidenceLedger):
        ledger._publish(transaction, set(), work)
    else:
        memory.__dict__.update(transaction.__dict__)
    return dict(replay=False, retired=sorted(retired), added=sorted(added))
