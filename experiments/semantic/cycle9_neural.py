"""Bounded real bidirectional forwards, Late Chunking controls and immutable views."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from perception.atom_lattice import LatticeExtractor, occurrence, embedding_boundaries
from perception.atom_pipeline import AtomPipeline, seed_atoms
from perception.atomspace import AtomSpace
from perception.contracts import Message
from perception.late_chunking import ContextEncoder
from perception.scheduling import Budget
from .cycle4_corpus import save
from .cycle8_corpus import sha


def cosine(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def controls(encoder, output, runtime):
    texts = [
        "My Jaguar waited beside the garage.",
        "My Jaguar waited beside the jungle.",
        "Beside the garage, my Jaguar waited.",
        "Beside the jungle, my Jaguar waited.",
    ]
    vectors = []
    receipts = []
    for i, text in enumerate(texts):
        message = Message(
            "control:" + str(i), "fixture", "author", "2026", text, "controls"
        )
        a = text.index("Jaguar")
        row = occurrence(message, [[a, a + 6]])
        values, receipt = encoder.encode(text, [row], Budget(120, 100))
        vectors.append(values["mean-prefix"][0])
        receipts.append(receipt)
    target_message = Message(
        "target-switch", "fixture", "author", "2026", texts[0], "controls"
    )
    rows = [
        occurrence(target_message, [[texts[0].index(w), texts[0].index(w) + len(w)]])
        for w in ("Jaguar", "garage")
    ]
    switched, switch_receipt = encoder.encode(
        target_message.content, rows, Budget(120, 100)
    )
    ids = encoder.tokenizer(texts[0], add_special_tokens=True)["input_ids"]
    solo = encoder.forward([ids])[0]
    right = encoder.forward([ids], pad_to=len(ids) + 12)[0]
    left = encoder.forward([ids], left_padding=True, pad_to=len(ids) + 12)[0]
    padding = max(
        float(np.max(np.abs(solo - right))), float(np.max(np.abs(solo - left)))
    )
    # Exact Unicode offsets, including combining marks and a discontinuous target.
    unicode_text = "Zoë’s red Jaguar waited at Café Élan; e\u0301choes followed."
    unicode_message = Message(
        "unicode", "fixture", "author", "2026", unicode_text, "controls"
    )
    unicode_rows = [
        occurrence(
            unicode_message,
            [[0, 3], [unicode_text.index("Café"), unicode_text.index("Café") + 4]],
        )
    ]
    _, unicode_receipt = encoder.encode(unicode_text, unicode_rows, Budget(120, 100))
    long_text = ("The engine waited beside the old garage. " * 90).strip()
    long_message = Message("long", "fixture", "author", "2026", long_text, "controls")
    long_rows = [
        occurrence(long_message, [[0, len(long_text)]]),
        occurrence(long_message, [[len(long_text) - 7, len(long_text) - 1]]),
    ]
    _, long_receipt = encoder.encode(long_text, long_rows, Budget(120, 100))
    # FP64 orthogonal invariance checks use actual contextual vectors, with no new encoder forwards.
    matrix = np.vstack(vectors).astype(np.float64)
    rng = np.random.default_rng(7)
    rotation, _ = np.linalg.qr(rng.normal(size=(1024, 1024)))
    transformed = matrix @ rotation
    before = matrix @ matrix.T
    after = transformed @ transformed.T
    invariant = float(np.max(np.abs(before - after)))
    # End-to-end optional encoder stage writes immutable files and actual typed View atoms.
    actual = Message(
        "neural-actual", "fixture", "author", "2026", texts[0], "actual-neural"
    )
    with AtomSpace(output / "actual-view-store", runtime) as space:
        space.apply("seed", seed_atoms())
        pipeline = AtomPipeline(space, encoder=encoder)
        stages = pipeline.run(actual, Budget(180, 5))
        followup = Message(
            "neural-actual-followup",
            "fixture",
            "author",
            "2027",
            "The Jaguar waited beside another garage.",
            "actual-neural",
        )
        followup_stages = pipeline.run(followup, Budget(180, 5))
        assert any(
            a[5] == "UNCALIBRATED_VECTOR_SCORE" for a in space.atoms("Hypothesis")
        )
        views = space.atoms("View")
        occurrences = {a[1] for a in space.atoms("Occurrence")}
        assert views and all(
            v[2] in occurrences and Path(v[4]).is_file() for v in views
        )
        view_receipt = dict(
            actual_views=len(views),
            native_stats=space.stats(),
            stages=stages,
            followup_stages=followup_stages,
            actual_query=views[:3],
        )
    result = dict(
        suffix_cosine=cosine(vectors[0], vectors[1]),
        prefix_cosine=cosine(vectors[2], vectors[3]),
        target_switch_cosine=cosine(*switched["mean-prefix"]),
        target_switch_forwards=switch_receipt["forward_calls"],
        padding_max_abs=padding,
        padding_tolerance=1e-5,
        padding_pass=padding <= 1e-5,
        orthogonal_fp64_gram_max_abs=invariant,
        orthogonal_pass=invariant <= 1e-10,
        unicode=unicode_receipt,
        long_context=long_receipt,
        actual_views=view_receipt,
        contextual_receipts=receipts,
        alignment="UNAVAILABLE_REPRESENTATION_CONTRACT: prior frozen maps use different carriers/pooling; no fabricated cross-model score",
    )
    assert result["padding_pass"] and result["orthogonal_pass"]
    assert result["target_switch_forwards"] == 1 and result["suffix_cosine"] < 0.99999
    assert long_receipt["window_count"] > 1 and long_receipt["truncated_tokens"] == 0
    save(output / "controls.json", result)
    np.savez(output / "control-vectors.npz", contextual=matrix, rotated=transformed)
    return result


def run(root, output, split, runtime, verification=False):
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError("Immutable neural shard exists")
    output.mkdir(parents=True)
    corpus = json.loads((root / "component-corpus.json").read_text())
    expected = json.loads((root / "component-data-lock.json").read_text())["artifacts"][
        "component-corpus.json"
    ]
    assert sha(root / "component-corpus.json") == expected
    if split == "final":
        import subprocess

        subprocess.check_call(
            [
                "git",
                "ls-files",
                "--error-unmatch",
                "docs/semantic-perception/cycle-9-selection.json",
            ],
            stdout=subprocess.DEVNULL,
        )
    encoder = ContextEncoder(
        ".semantic/cycle-4/models/1", root / "views", root, verification=verification
    )
    began = time.perf_counter()
    encoder.load()
    load_seconds = time.perf_counter() - began
    control = controls(encoder, output, runtime)
    cap = 1 if verification else 4 if split == "development" else 16
    extractor = LatticeExtractor()
    results = []
    for index, row in enumerate(corpus[split][:cap]):
        message = Message(
            row["id"], "component", "source", "2026", row["text"], row["id"]
        )
        rows = {
            mode: extractor.extract(message, mode)[1]
            for mode in ("whole", "fixed", "syntactic", "hierarchical")
        }
        record = dict(
            id=row["id"],
            arms={},
            cache_reused=False,
            spans={mode: len(r) for mode, r in rows.items()},
        )
        vectors = {}
        for arm, mode in (("A", "whole"), ("D", "syntactic"), ("E", "hierarchical")):
            try:
                values, receipt = encoder.encode(
                    message.content, rows[mode], Budget(180, 100)
                )
                record["arms"][arm] = dict(status="PASS", **receipt)
                vectors[arm] = values["mean-prefix"]
            except Exception as error:
                record["arms"][arm] = dict(
                    status="FAILED", error=type(error).__name__ + ": " + str(error)
                )
        for arm, mode, batch in (
            ("B", "fixed", 1),
            ("C", "syntactic", 1),
            ("C-batch8", "syntactic", 8),
        ):
            try:
                values, receipt = encoder.isolated(rows[mode], Budget(180, 200), batch)
                record["arms"][arm] = dict(status="PASS", **receipt)
                vectors[arm] = values
            except Exception as error:
                record["arms"][arm] = dict(
                    status="FAILED", error=type(error).__name__ + ": " + str(error)
                )
        # F/G use identical contextual representation contracts. Reuse E's immutable
        # values explicitly; additional feedback/reasoning is measured in native graph jobs.
        for arm in ("F", "G"):
            record["arms"][arm] = dict(
                status="REUSED_EXACT_E_VIEWS",
                additional_encoder_forwards=0,
                standalone_encoder_cost=record["arms"]["E"],
            )
        if "C" in vectors and "C-batch8" in vectors:
            record["isolated_padding_max_abs"] = float(
                np.max(np.abs(vectors["C"] - vectors["C-batch8"]))
            )
        if "C" in vectors and "D" in vectors:
            record["contextual_vs_isolated_mean_cosine"] = float(
                np.mean([cosine(a, b) for a, b in zip(vectors["C"], vectors["D"])])
            )
        # Non-primary boundary controls: sentence spans and fixed embedding-jump spans.
        doc = extractor.parse(message)
        record["sentence_control"] = dict(
            spans=len(list(doc.sents)),
            intervals=[[s.start_char, s.end_char] for s in doc.sents],
            encoder_forward_count=0,
            scope="input-derived boundary count, no separate graph-quality claim",
        )
        words = extractor.cheap(message)
        word_vectors, word_receipt = encoder.encode(
            message.content, words, Budget(180, 100)
        )
        boundary_rows = embedding_boundaries(
            message, words, word_vectors["mean-prefix"], threshold=0.5, max_words=12
        )
        record["embedding_boundary_control"] = dict(
            intervals=[r["components"][0] for r in boundary_rows],
            word_cap=96,
            encoded_words=len(words),
            threshold=0.5,
            max_words=12,
            threshold_tuned=False,
            encoder=word_receipt,
            source_characters_covered=words[-1]["components"][-1][1] if words else 0,
        )
        save(output / (str(index) + ".json"), record)
        np.savez(output / (str(index) + "-vectors.npz"), **vectors)
        results.append(record)
        print(
            json.dumps(
                dict(
                    completed_documents=index + 1,
                    split=split,
                    calls=encoder.forward_calls,
                )
            ),
            flush=True,
        )
    final = dict(
        split=split,
        documents=len(results),
        model_load_seconds=load_seconds,
        actual_forward_calls=encoder.forward_calls,
        actual_encoded_sequences=encoder.encoded_sequences,
        actual_tokens=encoder.tokens,
        controls=control,
        rows=results,
        graph_noninferiority_gate="BLOCKED_ANNOTATION",
        full_context_quality_gate="BLOCKED_ANNOTATION",
        pooling_claim="One forward per declared bidirectional context window; all selected spans pooled from its token states",
        embedding_boundary_control="Fixed cosine threshold .5, at most 12 words per span and first 96 input words; no label tuning",
        calibration="UNAVAILABLE independent lexical ambiguity labels; no score is described as a posterior",
    )
    save(output / "results.json", final)
    print(
        json.dumps(
            {
                k: final[k]
                for k in (
                    "split",
                    "documents",
                    "model_load_seconds",
                    "actual_forward_calls",
                    "actual_encoded_sequences",
                    "actual_tokens",
                    "graph_noninferiority_gate",
                )
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".semantic/cycle-9")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--split", choices=["development", "final"], default="development"
    )
    parser.add_argument("--runtime", default="/tmp/iter-cycle5-petta-clean-akvg6w11")
    parser.add_argument("--verification", action="store_true")
    args = parser.parse_args()
    run(args.root, args.output, args.split, args.runtime, args.verification)
