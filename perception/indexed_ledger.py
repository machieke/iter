"""Opt-in affected-span transactions with the reference belief update unchanged."""

import copy
from collections import defaultdict

from .contracts import UNKNOWN
from .evidence import EvidenceLedger, EvidencePacket
from .memory import WorkingMemory


class _IndexedRecords(dict):
    """Index dictionary replacement, including ordinary reasoner insertions.

    Indexed fields (span_id/dependencies) are immutable after insertion. Mutable
    evidence active flags and relation status do not affect these indexes.
    """

    def __init__(self, values, keys):
        super().__init__()
        self.keys_for = keys
        self.by_key = defaultdict(dict)
        self.order = {}
        self.sequence = 0
        self.update(values)

    def __setitem__(self, identifier, value):
        if identifier in self:
            for key in self.keys_for(self[identifier]):
                self.by_key[key].pop(identifier, None)
        else:
            self.order[identifier] = self.sequence
            self.sequence += 1
        super().__setitem__(identifier, value)
        for key in self.keys_for(value):
            self.by_key[key][identifier] = None

    def __delitem__(self, identifier):
        for key in self.keys_for(self[identifier]):
            self.by_key[key].pop(identifier, None)
        self.order.pop(identifier)
        super().__delitem__(identifier)

    def update(self, values=(), **kwargs):
        for key, value in dict(values, **kwargs).items():
            self[key] = value

    def pop(self, key, *default):
        if key in self:
            value = self[key]
            del self[key]
            return value
        if default:
            return default[0]
        raise KeyError(key)

    def clear(self):
        for key in list(self):
            del self[key]

    def setdefault(self, key, value=None):
        if key not in self:
            self[key] = value
        return self[key]

    def popitem(self):
        if not self:
            raise KeyError("empty record index")
        key = next(reversed(self))
        return key, self.pop(key)

    def __ior__(self, other):
        self.update(other)
        return self


class IndexedEvidenceLedger(EvidenceLedger):
    """Index packet edges; copy only affected active evidence and relation closure.

    Cost still grows with historical evidence on affected spans, active evidence
    grouping, reachable dependencies, and full snapshot serialization. This is
    an in-process atomic publication contract, not thread-safe shared mutation.
    """

    def __init__(self, memory, calibration_ids, max_dependencies=2048):
        super().__init__(memory, calibration_ids, max_dependencies)
        self._attach_indexes()
        self.active_by_span = defaultdict(dict)
        self.reverse_packets = defaultdict(dict)
        self.last_work = {}

    def _attach_indexes(self):
        self.memory.evidence = _IndexedRecords(
            self.memory.evidence, lambda e: [e.span_id]
        )
        self.memory.relations = _IndexedRecords(
            self.memory.relations, lambda r: r.dependencies
        )

    def _closure(self, retired):
        retired = set(retired)
        queue = list(retired)
        traversed = 0
        while queue:
            parent = queue.pop()
            for child in self.reverse_packets.get(parent, {}):
                traversed += 1
                if child not in retired and child not in self.retired:
                    retired.add(child)
                    queue.append(child)
        return retired, traversed

    def _transaction(self, affected, retired):
        memory = self.memory
        transaction = WorkingMemory(
            memory.unknown_prior,
            memory.grounding_threshold,
            memory.confidence_threshold,
        )
        transaction.version = memory.version
        transaction.candidates = {
            s: copy.deepcopy(memory.candidates[s])
            for s in affected
            if s in memory.candidates
        }
        transaction.hypotheses = {
            s: copy.deepcopy(memory.hypotheses[s])
            for s in affected
            if s in memory.hypotheses
        }
        inspected = {
            key for span in affected for key in memory.evidence.by_key.get(span, {})
        }
        evidence = {key for key in inspected if memory.evidence[key].active} | retired
        transaction.evidence = {
            k: copy.deepcopy(memory.evidence[k])
            for k in sorted(evidence, key=memory.evidence.order.get)
        }
        changed = set(affected) | {
            h.hypothesis_id
            for span in affected
            for h in memory.hypotheses.get(span, [])
        }
        queue, relations = list(changed), set()
        while queue:
            key = queue.pop()
            for child in memory.relations.by_key.get(key, {}):
                if child not in relations:
                    relations.add(child)
                    queue.append(child)
        transaction.relations = {
            k: copy.deepcopy(memory.relations[k])
            for k in sorted(relations, key=memory.relations.order.get)
        }
        work = dict(
            affected_spans=len(affected),
            inspected_span_history=len(inspected),
            copied_evidence=len(evidence),
            reachable_relations=len(relations),
            total_history=len(memory.history),
            total_packets=len(self.packets),
        )
        return transaction, work

    def _publish(self, transaction, retired, work):
        memory = self.memory
        memory.candidates.update(transaction.candidates)
        memory.evidence.update(transaction.evidence)
        memory.hypotheses.update(transaction.hypotheses)
        memory.relations.update(transaction.relations)
        memory.history.extend(transaction.history)
        memory.version = transaction.version
        for key in sorted(retired):
            self.active_by_span[self.packets[key].span_id].pop(key, None)
        self.retired.update(retired)
        self.last_work = work

    def apply(self, packet, candidates):
        identifier = packet.packet_id
        if identifier in self.packets:
            return dict(replay=True, affected=[], retired=[])
        if packet.calibration_id not in self.calibration_ids:
            raise ValueError("Packet likelihoods have an unaccepted calibration")
        if len(packet.dependencies) + len(packet.retracts) > self.max_dependencies:
            raise ValueError("Packet dependency budget exceeded")
        if any(d not in self.packets or d in self.retired for d in packet.dependencies):
            raise ValueError("Packet depends on unavailable or retracted evidence")
        if any(r not in self.packets for r in packet.retracts):
            raise ValueError("Retraction references unknown evidence")
        selected = sorted(set(candidates) - {UNKNOWN}) + [UNKNOWN]
        if set(packet.likelihoods) != set(selected):
            raise ValueError("Packet likelihoods must match the complete candidate set")
        retired = set(packet.retracts)
        for key in self.active_by_span.get(packet.span_id, {}):
            old = self.packets[key]
            if set(old.likelihoods) != set(selected) or (
                old.kind == packet.kind == "snapshot"
                and old.correlation_group == packet.correlation_group
            ):
                retired.add(key)
        retired, edges = self._closure(retired)
        if set(packet.dependencies) & retired:
            raise ValueError("A correction cannot depend on the evidence it retracts")
        affected = {packet.span_id} | {self.packets[k].span_id for k in retired}
        transaction, work = self._transaction(affected, retired)
        work["packet_edges_visited"] = edges
        for key in sorted(retired):
            transaction.evidence[key].active = False
            transaction.history.append(
                dict(event="packet_retracted", id=key, by=identifier)
            )
        transaction.candidates[packet.span_id] = selected
        for item in transaction.evidence.values():
            if (
                item.span_id == packet.span_id
                and item.active
                and set(item.likelihoods) != set(selected)
            ):
                item.active = False
                transaction.history.append(
                    {
                        "event": "evidence_retracted",
                        "id": item.evidence_id,
                        "reason": "candidate contract invalidation",
                    }
                )
        transaction.evidence[identifier] = packet.to_evidence()
        transaction.history.append(dict(event="packet_added", id=identifier))
        for span in sorted(affected):
            transaction._revise(span, "atomic packet transaction")
        self._publish(transaction, retired, work)
        self.packets[identifier] = copy.deepcopy(packet)
        self.active_by_span[packet.span_id][identifier] = None
        for dependency in packet.dependencies:
            self.reverse_packets[dependency][identifier] = None
        return dict(replay=False, affected=sorted(affected), retired=sorted(retired))

    def activate(self, span_id, candidates):
        selected = sorted(set(candidates) - {UNKNOWN}) + [UNKNOWN]
        if self.memory.candidates.get(span_id) == selected:
            return self.memory.hypotheses[span_id]
        retired, edges = self._closure(self.active_by_span.get(span_id, {}))
        affected = {span_id} | {self.packets[k].span_id for k in retired}
        transaction, work = self._transaction(affected, retired)
        work["packet_edges_visited"] = edges
        for key in sorted(retired):
            transaction.evidence[key].active = False
        transaction.candidates[span_id] = selected
        for item in transaction.evidence.values():
            if item.span_id == span_id and set(item.likelihoods) != set(selected):
                item.active = False
        for span in sorted(affected):
            transaction._revise(span, "candidate contract invalidation")
        self._publish(transaction, retired, work)
        return self.memory.hypotheses[span_id]

    @classmethod
    def restore(cls, memory, state):
        result = super().restore(memory, state)
        for identifier, packet in result.packets.items():
            if identifier not in result.retired:
                result.active_by_span[packet.span_id][identifier] = None
            for dependency in packet.dependencies:
                result.reverse_packets[dependency][identifier] = None
        if len(result.packets) != len(state["packets"]):
            raise ValueError("Duplicate persisted packet identity")
        if any(not isinstance(p, EvidencePacket) for p in result.packets.values()):
            raise ValueError("Invalid persisted packet")
        return result
