"""Bounded pinned learned-coreference and schema-validated generative observations."""

import argparse
import json
import os
import time
from pathlib import Path

from perception.contracts import digest
from perception.structured_observations import (
    GENERATION_INSTRUCTION,
    validate_observations,
)

from .cycle4_corpus import save
from .cycle6_corpus import sha
from .cycle7_dialogue import load
from .cycle7_resources import check_lease


def inputs(root):
    corpus, _ = load(root)
    rows = []
    for split, cap in (("calibration", 64), ("development", 64), ("final", 128)):
        eligible = []
        for dialogue in corpus[split]:
            for i, turn in enumerate(dialogue["turns"]):
                if turn["speaker"] != "USER":
                    continue
                context = dialogue["turns"][max(0, i - 2) : i + 1]
                text = ""
                offsets = []
                for t in context:
                    if text:
                        text += "\n"
                    start = len(text)
                    text += t["text"]
                    offsets.append(dict(id=t["id"], start=start, end=len(text)))
                eligible.append(
                    dict(
                        id=turn["id"],
                        dialogue=dialogue["id"],
                        split=split,
                        text=text,
                        mappings=offsets,
                        current_start=offsets[-1]["start"],
                    )
                )
        rows.extend(
            sorted(eligible, key=lambda r: digest(["cycle7-observation", r["id"]]))[
                :cap
            ]
        )
    return rows


def run(root, kind, phase, selected_ids=None, fresh=False):
    root = Path(root)
    rows = inputs(root)
    directory = root / ("learned-" + kind + ("-live" if fresh else ""))
    directory.mkdir(exist_ok=True)
    model_name = "biu-nlp--f-coref" if kind == "coref" else "Qwen--Qwen3-0.6B"
    model_path = root / "observation-models" / model_name
    assets = json.loads((model_path / "asset-lock.json").read_text())
    for asset in assets["files"]:
        if sha(model_path / asset["name"]) != asset["sha256"]:
            raise ValueError("Observation model changed")
    identity = dict(
        model=assets["model"],
        revision=assets["revision"],
        assets_hash=sha(model_path / "asset-lock.json"),
        input_hash=digest(rows),
        kind=kind,
        threads=2,
        precision="float32",
        max_new_tokens=128,
        temperature=None,
        do_sample=False,
        prompt_hash=digest(GENERATION_INSTRUCTION) if kind == "generative" else None,
        scope="Three-turn local context; exact Unicode mappings; final annotations sealed",
    )
    if (directory / "identity.json").exists() and json.loads(
        (directory / "identity.json").read_text()
    ) != identity:
        raise ValueError("Observation experiment identity changed")
    save(directory / "identity.json", identity)
    model_id = digest(identity)
    if selected_ids is not None:
        rows = [r for r in rows if r["id"] in selected_ids]
        if {r["id"] for r in rows} != set(selected_ids):
            raise ValueError("Missing live observation input")
    if phase == "pilot":
        if selected_ids is None:
            rows = [r for r in rows if r["split"] == "development"][:8]
    else:
        pilot = json.loads((directory / "pilot.json").read_text())
        deadline, _ = check_lease(root)
        forecast = pilot["mean_seconds"] * len(rows) * 1.5 + 120
        if forecast > deadline - time.time():
            save(
                directory / "admission.json",
                dict(
                    status="RESOURCE_BLOCKED",
                    forecast_seconds=forecast,
                    available_seconds=deadline - time.time(),
                    complete_rows=len(rows),
                ),
            )
            return
        save(
            directory / "admission.json",
            dict(status="ADMITTED", forecast_seconds=forecast, complete_rows=len(rows)),
        )
    import torch

    torch.set_num_threads(2)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if kind == "coref":
        import spacy
        from fastcoref import FCoref

        # A local tokenizer-only spaCy component prevents implicit downloads.
        model = FCoref(
            model_name_or_path=str(model_path),
            device="cpu",
            nlp=spacy.blank("en"),
            enable_progress_bar=False,
        )
    else:
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            StoppingCriteria,
            StoppingCriteriaList,
        )

        tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=False,
            torch_dtype=torch.float32,
            attn_implementation="sdpa",
        ).eval()

        class LeaseStop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                check_lease(root)
                return False

        stops = StoppingCriteriaList([LeaseStop()])
    results = []
    for row in rows:
        path = directory / (digest(row["id"]) + ".json")
        if path.exists():
            results.append(json.loads(path.read_text()))
            continue
        check_lease(root)
        start = time.monotonic()
        record = dict(
            id=row["id"],
            dialogue=row["dialogue"],
            split=row["split"],
            model_id=model_id,
            mappings=row["mappings"],
            current_start=row["current_start"],
            status="VALID",
            error=None,
        )
        try:
            if kind == "coref":
                prediction = model.predict([row["text"]], max_tokens_in_batch=512)[0]
                clusters = prediction.get_clusters(as_strings=False)
                spans = []
                relations = []
                for cluster in clusters:
                    indices = []
                    for a, b in cluster:
                        if not 0 <= a < b <= len(row["text"]):
                            raise ValueError("Coreference offset out of source range")
                        indices.append(len(spans))
                        surface = row["text"][a:b]
                        occurrence = sum(
                            1
                            for _ in __import__("re").finditer(
                                __import__("re").escape(surface), row["text"][:a]
                            )
                        )
                        spans.append(
                            dict(
                                text=surface,
                                occurrence=occurrence,
                                kind="REFERENCE",
                                polarity="unknown",
                                modality="unknown",
                                confidence=0.0,
                            )
                        )
                    for a, b in zip(indices, indices[1:]):
                        relations.append(
                            dict(subject=a, object=b, predicate="coreference")
                        )
                record["observations"] = validate_observations(
                    dict(spans=spans, relations=relations),
                    row["text"],
                    row["id"],
                    model_id,
                )
                record["coreference_clusters"] = clusters
            else:
                prompt = tokenizer.apply_chat_template(
                    [
                        dict(role="system", content=GENERATION_INSTRUCTION),
                        dict(role="user", content="DIALOGUE TEXT:\n" + row["text"]),
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                tokenized = tokenizer(prompt, return_tensors="pt")
                if tokenized.input_ids.shape[1] > 1024:
                    raise ValueError(
                        "Input exceeds registered 1024-token pilot ceiling"
                    )
                with torch.inference_mode():
                    generated = model.generate(
                        **tokenized,
                        max_new_tokens=128,
                        do_sample=False,
                        stopping_criteria=stops,
                        pad_token_id=tokenizer.eos_token_id
                    )
                raw = tokenizer.decode(
                    generated[0, tokenized.input_ids.shape[1] :],
                    skip_special_tokens=True,
                )
                record["raw_output"] = raw
                record["output_tokens"] = int(
                    generated.shape[1] - tokenized.input_ids.shape[1]
                )
                record["observations"] = validate_observations(
                    raw, row["text"], row["id"], model_id
                )
        except (ValueError, TypeError, KeyError, IndexError) as error:
            record.update(
                status="INVALID_ABSTAIN",
                error=type(error).__name__ + ": " + str(error),
                observations=dict(spans=[], relations=[], retractions=[]),
            )
        record["seconds"] = time.monotonic() - start
        save(path, record)
        results.append(record)
        print(
            json.dumps(
                {k: record[k] for k in ("id", "split", "status", "seconds", "error")}
            ),
            flush=True,
        )
    summary = dict(
        rows=len(results),
        valid=sum(r["status"] == "VALID" for r in results),
        mean_seconds=sum(r["seconds"] for r in results) / max(1, len(results)),
        seconds=sum(r["seconds"] for r in results),
        identity=identity,
        independent_semantic_gold=False,
        quality_gate="BLOCKED: independent coreference/semantic annotation unavailable",
    )
    save(directory / (phase + ".json"), summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["coref", "generative"])
    p.add_argument("phase", choices=["pilot", "full"])
    p.add_argument("--root", default=".semantic/cycle-7")
    a = p.parse_args()
    run(a.root, a.kind, a.phase)
