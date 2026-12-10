"""Optional relation candidate refinement sharing actual contextual token forwards."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .atom_lattice import LatticeExtractor, occurrence_atoms
from .context_relations import (
    bounded_pairs,
    relation_rows,
    features,
    proposal_atoms,
    RelationScorer,
)
from .late_chunking import ContextEncoder


class RelationEncoder(ContextEncoder):
    def __init__(self, *args, relation_scorer, relation_manifest, **kwargs):
        super().__init__(*args, **kwargs)
        manifest = json.loads(Path(relation_manifest).read_text())
        scorer = Path(relation_scorer)
        checksum = hashlib.sha256(scorer.read_bytes()).hexdigest()
        if (
            manifest["encoder_contract"] != asdict(self.contracts["mean-prefix"])
            or manifest["sha256"] != checksum
            or manifest["feature_width"] != 398
        ):
            raise ValueError("Relation scorer/encoder contract mismatch")
        self.scorer = RelationScorer.load(scorer)
        self.scorer_contract = "relation398:" + checksum
        self.extractor = LatticeExtractor()

    def attach(self, message, rows, budget):
        doc = self.extractor.parse(message)
        endpoints = []
        for r in rows:
            if not set(r["kinds"]) & {"ENTITY", "NOUN_PHRASE", "PROPN", "NOUN", "PRON"}:
                continue
            r = dict(r)
            span = doc.char_span(*r["components"][0], alignment_mode="expand")
            r["dependency"] = span.root.dep_ if span else "UNKNOWN"
            endpoints.append(r)
        pairs, pair_counts = bounded_pairs(endpoints)
        auxiliary, lookup = relation_rows(message, doc, endpoints, pairs)
        combined = {r["id"]: r for r in [*rows, *auxiliary]}
        additions, receipt = super().attach(message, list(combined.values()), budget)
        vectors = {
            a[2]: np.load(a[4], allow_pickle=False)
            for a in additions
            if a[0] == "View" and a[3] == self.contracts["mean-prefix"].identity
        }
        x = features(endpoints, pairs, lookup, vectors)
        predictions = self.scorer.predict(x)
        for r in auxiliary:
            additions.extend(occurrence_atoms(r, "relation-context-pool-v1"))
        additions.extend(
            proposal_atoms(message, endpoints, pairs, predictions, self.scorer_contract)
        )
        receipt["relation_proposals"] = dict(
            pairs=pair_counts,
            feature_width=398,
            scorer_contract=self.scorer_contract,
            source="same token windows; no pair re-encoding",
            new_independent_evidence=0,
        )
        return additions, receipt
