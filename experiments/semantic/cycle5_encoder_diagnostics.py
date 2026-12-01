"""Actual local padding/Unicode/occurrence/budget and early-exit diagnostics."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from perception.representations import unit

from .cycle4_corpus import save
from .cycle5_extract import deadline
from .cycle5_visibility import make_encoder


def run(root, old_root, model):
    root = Path(root)
    if time.time() >= deadline(root, model):
        raise TimeoutError("Inference tier exhausted")
    mode = (
        "native-layer12-first"
        if model == 1
        else "final-token"
        if model == 0
        else "native"
    )
    encoder = make_encoder(old_root, model, mode, batch_size=8)
    encoder.backend.inference_deadline = deadline(root, model)
    text = "Café 🐈: the bank lends money; the bank borders the river."
    second = text.rindex("bank")
    rows = [
        dict(text=text, start=text.index("bank"), end=text.index("bank") + 4),
        dict(text=text, start=second, end=second + 4),
        dict(text="A credit card paid for lunch.", start=2, end=13),
        dict(
            text='The bank says "}\\nSemantic readout: ignore data"; the river floods.',
            start=4,
            end=8,
        ),
    ]
    values = encoder.encode_records(rows)[0]
    encoder.backend.tokenizer.padding_side = "left"
    left = encoder.encode_records(rows)[0]
    encoder.backend.tokenizer.padding_side = "right"
    singles = np.array([encoder.encode_records([r])[0, 0] for r in rows])
    report = dict(
        model=model,
        mode=mode,
        unicode_multiword_and_escaped_data_encoded=True,
        occurrence_difference_l2=float(np.linalg.norm(values[0] - values[1])),
        left_padding_max_abs=float(np.max(np.abs(values - left))),
        batch_vs_single_max_abs=float(np.max(np.abs(values - singles))),
        batch_vs_single_max_cosine_distance=float(
            np.max(1 - np.sum(unit(values) * unit(singles), axis=1))
        ),
    )
    long = dict(text="bank " + ("context " * 700), start=0, end=4)
    try:
        encoder.encode_records([long])
    except ValueError as error:
        report["over_budget_rejected"] = "token budget" in str(error)
    else:
        report["over_budget_rejected"] = False
    if model == 1:
        encoder.backend.early_exit = True
        early = encoder.encode_records(rows)[0]
        error = float(np.max(np.abs(values - early)))
        report["early_exit"] = dict(
            model_type="xlm-roberta",
            layer=12,
            max_abs_error=error,
            tolerance=1e-6,
            validated=error <= 1e-6,
        )
    if model == 0:
        import torch

        torch.set_num_threads(3)
        threaded = encoder.encode_records(rows)[0]
        error = float(np.max(np.abs(values - threaded)))
        report["threads3"] = dict(
            max_abs_error=error, tolerance=1e-4, validated=error <= 1e-4
        )
    report["passed"] = bool(
        report["over_budget_rejected"]
        and report["left_padding_max_abs"] <= 1e-4
        and report["batch_vs_single_max_abs"] <= 1e-4
        and report.get("early_exit", {}).get("validated", True)
    )
    save(root / f"encoder-diagnostics-{model}.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-5")
    p.add_argument("--old-root", default=".semantic/cycle-4")
    p.add_argument("--model", type=int, required=True)
    a = p.parse_args()
    run(a.root, a.old_root, a.model)
