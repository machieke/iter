"""Optional event candidates and relation scores from one shared context encoding."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .atom_lattice import LatticeExtractor, occurrence, occurrence_atoms
from .composition import ENTITY_KINDS, event_frames
from .context_relations import relation_rows, proposal_atoms, RelationScorer
from .event_relations import (
    event_pairs,
    event_features,
    pair_evidence,
    existence_atoms,
    WIDTHS,
)
from .late_chunking import ContextEncoder


class EventRelationEncoder(ContextEncoder):
    def __init__(self, *args, relation_scorer, relation_manifest, **kwargs):
        super().__init__(*args, **kwargs)
        manifest = json.loads(Path(relation_manifest).read_text())
        path = Path(relation_scorer)
        self.feature_kind = manifest["feature_kind"]
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        if (
            self.feature_kind not in WIDTHS
            or manifest["feature_width"] != WIDTHS[self.feature_kind]
            or manifest["encoder_contract"] != asdict(self.contracts["mean-prefix"])
            or manifest["sha256"] != checksum
        ):
            raise ValueError("Event relation scorer/encoder contract mismatch")
        self.scorer = RelationScorer.load(path)
        if self.scorer.weight.shape[0] != WIDTHS[self.feature_kind]:
            raise ValueError("Event feature width mismatch")
        self.scorer_contract = "event-relation-v1:" + self.feature_kind + ":" + checksum
        self.extractor = LatticeExtractor()

    def attach(self, message, rows, budget):
        doc = self.extractor.parse(message)
        endpoints = []
        for r in rows:
            if not set(r["kinds"]) & ENTITY_KINDS:
                continue
            r = dict(r)
            span = doc.char_span(*r["components"][0], alignment_mode="expand")
            r["dependency"] = span.root.dep_ if span else "UNKNOWN"
            endpoints.append(r)
        pairs, counts = event_pairs(doc, endpoints)
        auxiliary, lookup = relation_rows(message, doc, endpoints, pairs)
        for frame in event_frames(doc)[0]:
            t = doc[frame["trigger"]]
            auxiliary.append(
                occurrence(
                    message, [[t.idx, t.idx + len(t.text)]], ["EVENT_RELATION_POOL"]
                )
            )
        combined = {r["id"]: r for r in [*rows, *auxiliary]}
        adds, receipt = super().attach(message, list(combined.values()), budget)
        vectors = {
            a[2]: np.load(a[4], allow_pickle=False)
            for a in adds
            if a[0] == "View" and a[3] == self.contracts["mean-prefix"].identity
        }
        spec = dict(rows=endpoints, pairs=pairs, lookup=lookup)
        x = event_features(message, doc, spec, vectors, self.feature_kind)
        predictions = self.scorer.predict(x)
        evidence = pair_evidence(message, doc, endpoints, pairs)
        for row in auxiliary:
            adds.extend(occurrence_atoms(row, "event-relation-feature-pool-v1"))
        adds.extend(existence_atoms(message, endpoints, pairs, evidence))
        adds.extend(
            proposal_atoms(message, endpoints, pairs, predictions, self.scorer_contract)
        )
        receipt["event_relations"] = dict(
            pair_counts=counts,
            feature_kind=self.feature_kind,
            feature_width=WIDTHS[self.feature_kind],
            auxiliary_pool_count=len(combined) - len(rows),
            scorer_contract=self.scorer_contract,
            new_independent_evidence=0,
            source="One shared context window encoding; native hypotheses only",
        )
        return adds, receipt
