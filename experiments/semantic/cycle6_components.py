"""Production extractor coverage on a fixed natural annotation subset."""

import gzip
import json
import time
from pathlib import Path

from perception.context import ConservativeExtractor
from perception.contracts import Message, digest

from .cycle4_corpus import save
from .cycle6_dialogue import Linker, load


def run(root):
    root = Path(root)
    corpus, schemas = load(root, True)
    linker = Linker(corpus, schemas)
    aliases = sorted({v for values in linker.vocabulary.values() for v in values})
    extractor = ConservativeExtractor(aliases)
    subset = sorted(corpus["final"], key=lambda d: digest(d["id"]))[:64]
    counts = dict(
        conservative=dict(found=0, proposed=0, gold=0, seconds=0.0),
        parser=dict(found=0, proposed=0, gold=0),
    )
    relations, references, corrections, user_turns = 0, 0, 0, 0
    for dialogue in subset:
        path = root / "sgd-parser" / (digest(dialogue["id"]) + ".json.gz")
        cached = json.loads(gzip.decompress(path.read_bytes()))
        for turn in dialogue["turns"]:
            if turn["speaker"] != "USER":
                continue
            user_turns += 1
            expected = {
                (s["start"], s["end"]) for s in dialogue["labels"][turn["id"]]["slots"]
            }
            message = Message(
                turn["id"],
                "sgd",
                dialogue["id"],
                str(turn["turn"]),
                turn["text"],
                dialogue["id"],
            )
            started = time.perf_counter()
            spans, _ = extractor.extract(message)
            counts["conservative"]["seconds"] += time.perf_counter() - started
            proposed = {
                (s.start_offset, s.end_offset) for s in spans if s.span_type != "EVENT"
            }
            structured = cached["structured"][turn["id"]]
            parser = {
                (s["start_offset"], s["end_offset"])
                for s in structured["spans"]
                if s["span_type"] != "EVENT"
            }
            for name, result in [("conservative", proposed), ("parser", parser)]:
                counts[name]["found"] += len(expected & result)
                counts[name]["proposed"] += len(result)
                counts[name]["gold"] += len(expected)
            relations += len(structured["relations"])
            references += sum(
                s["span_type"] == "REFERENCE" for s in structured["spans"]
            )
            corrections += sum(
                r["predicate"] == "possible-correction" for r in structured["relations"]
            )
    for method in counts.values():
        method["exact_gold_slot_span_coverage"] = method["found"] / max(
            1, method["gold"]
        )
    report = dict(
        dialogues=len(subset),
        user_turns=user_turns,
        subset_hash=digest([d["id"] for d in subset]),
        vocabulary_aliases=len(aliases),
        methods=counts,
        scope="Coverage of annotated noncategorical slot bounds by actual production extractors",
        precision_f1="Not identifiable for unrestricted semantic spans: SGD labels slot mentions, not every semantic span; linked-slot F1 is reported in the full dialogue experiment",
        parser_relations=relations,
        unresolved_reference_spans=references,
        possible_corrections=corrections,
        coreference_scope_validation="INCONCLUSIVE: no independent referent/scope gold",
        automatic_inputs="Message text and published-schema/training vocabulary only; no target bounds or gold service IDs",
        parser_cost="Measured in the full cached parser inference; this audit reuses its production-adapter outputs",
    )
    save(root / "component-results.json", report)
    save("docs/semantic-perception/cycle-6-component-metrics.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    run(".semantic/cycle-6")
