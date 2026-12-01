"""Controlled development eligibility; labels here are authored, never final data."""

import argparse
import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from perception.contracts import digest
from perception.readout import TargetReadoutEncoder
from perception.representations import LocalEmbeddingEncoder, unit

from .cycle4_corpus import save
from .cycle4_extra import instruction
from .cycle4_extract import contract_for, specs

PAIRS = [
    (
        "bank",
        "a financial institution for savings and loans",
        "the land along a river",
        "Customers deposit their savings.",
        "The river flooded its shoreline.",
    ),
    (
        "bat",
        "a flying nocturnal mammal",
        "a club used to hit a ball",
        "It flies at night and catches insects.",
        "The batter used it to hit a baseball.",
    ),
    (
        "seal",
        "a marine mammal with flippers",
        "a closure that prevents leaks",
        "It swims in the ocean and eats fish.",
        "It prevents water from leaking through the lid.",
    ),
    (
        "crane",
        "a large long-necked bird",
        "a machine for lifting heavy loads",
        "Its feathers and long beak were visible.",
        "The construction crew lifted steel beams with it.",
    ),
    (
        "bass",
        "a low musical voice or instrument",
        "a freshwater fish",
        "Its deep notes accompanied the singer.",
        "The angler caught it in the lake.",
    ),
    (
        "port",
        "a harbor for ships",
        "a connection socket on a computer",
        "Cargo ships docked beside the wharf.",
        "The USB cable plugs into the computer here.",
    ),
    (
        "spring",
        "the season following winter",
        "an elastic metal coil",
        "Flowers bloom after the winter snow melts.",
        "The metal coil compresses and rebounds.",
    ),
    (
        "mouse",
        "a small rodent",
        "a handheld computer pointing device",
        "It has whiskers and eats seeds.",
        "Clicking it moves the computer cursor.",
    ),
    (
        "pitch",
        "the perceived frequency of a sound",
        "an area used for playing sports",
        "The violin note sounded very high.",
        "The soccer team played on its grass.",
    ),
    (
        "palm",
        "the inner surface of the hand",
        "a tropical tree",
        "The fingers extend from this part of the hand.",
        "Its fronds shaded the tropical beach.",
    ),
    (
        "bark",
        "the outer covering of a tree",
        "the sharp cry of a dog",
        "The trunk was covered in rough wood.",
        "The dog made a loud warning sound.",
    ),
    (
        "match",
        "a small stick for lighting a fire",
        "a sporting contest",
        "The flame ignited when the stick was struck.",
        "Two tennis players competed for the championship.",
    ),
    (
        "draft",
        "a preliminary version of a document",
        "a current of air",
        "The writer revised the unfinished manuscript.",
        "Cold air entered through the open window.",
    ),
    (
        "mole",
        "a small burrowing mammal",
        "a spy operating inside an organization",
        "It digs underground tunnels with its paws.",
        "The secret agent leaked classified information.",
    ),
    (
        "organ",
        "a functional part of a living body",
        "a keyboard musical instrument",
        "The surgeon examined the liver tissue.",
        "The musician played its pipes in the church.",
    ),
    (
        "coach",
        "a person who trains athletes",
        "a bus carrying passengers",
        "The trainer gave the team instructions.",
        "Passengers boarded the bus for a long journey.",
    ),
    (
        "cell",
        "the smallest structural unit of life",
        "a small prison room",
        "The biologist observed its nucleus.",
        "The prisoner was locked behind its bars.",
    ),
    (
        "club",
        "an association of people",
        "a heavy stick used as a weapon",
        "Members meet weekly to discuss their shared hobby.",
        "The attacker swung a heavy wooden stick.",
    ),
    (
        "light",
        "visible electromagnetic radiation",
        "having little weight",
        "The lamp illuminated the dark room.",
        "The suitcase weighs very little and is easy to carry.",
    ),
    (
        "date",
        "a day identified on a calendar",
        "the sweet fruit of a palm tree",
        "The appointment is scheduled for June third.",
        "The sweet brown fruit was eaten for dessert.",
    ),
]
MODES = [
    "native",
    "final-token",
    "eos",
    "repeat-target",
    "marked-context",
    "whole-message",
]


def fixtures():
    rows, definitions = [], []
    for expression, *parts in PAIRS:
        meanings, clues = parts[:2], parts[2:]
        for sense, meaning in enumerate(meanings):
            definitions.append(
                dict(
                    id=f"definition:{expression}:{sense}",
                    text=f"{expression}: {meaning}.",
                    start=0,
                    end=len(expression),
                    expression=expression,
                    gold=sense,
                )
            )
        base = f"The {expression} is mentioned here. "
        neutral = "The report contains additional details."
        irrelevant = "The surrounding room has white walls."
        cases = [("neutral", base + neutral, 0), ("irrelevant", base + irrelevant, 0)]
        for sense, clue in enumerate(clues):
            cases.extend(
                [
                    ("suffix", base + clue, sense),
                    ("prefix", clue + " " + base, sense),
                    (
                        "negated",
                        base
                        + f"It is not about {meanings[1 - sense]}; instead, {clue}",
                        sense,
                    ),
                    (
                        "correction",
                        base
                        + clues[1 - sense]
                        + " Correction: that description was wrong. "
                        + clue,
                        sense,
                    ),
                ]
            )
        cases.append(
            (
                "competing",
                base + clues[0] + " A different speaker says: " + clues[1],
                -1,
            )
        )
        for index, (kind, text, gold) in enumerate(cases):
            start = text.index(base) + len("The ")
            rows.append(
                dict(
                    id=f"visibility:{expression}:{index}",
                    text=text,
                    start=start,
                    end=start + len(expression),
                    expression=expression,
                    kind=kind,
                    gold=gold,
                )
            )
        text = f"The {expression} is discussed first. {clues[0]} Separately, the {expression} is discussed second. {clues[1]}"
        for sense, start in enumerate(
            [len("The "), text.index("Separately, the ") + len("Separately, the ")]
        ):
            rows.append(
                dict(
                    id=f"switch:{expression}:{sense}",
                    text=text,
                    start=start,
                    end=start + len(expression),
                    expression=expression,
                    kind="switch",
                    gold=sense,
                )
            )
    return rows, definitions


def make_encoder(old_root, model, mode, threads=1, batch_size=16, backend=None):
    spec = specs()[model]
    selected = json.loads(
        (
            Path(old_root)
            / ("highwidth-selection-lock.json" if model == 3 else "selection-lock.json")
        ).read_text()
    )
    if model == 3:
        old_view = selected.get(
            "selected_view", selected.get("selected_views", {}).get("3", [4, "first"])
        )
    elif model >= 4:
        old_view = (spec["layers"], "first")
    else:
        old_view = selected["selected_views"][str(model)]
    native = mode.startswith("native")
    if mode.startswith("native-layer"):
        layer_name, pool_name = mode.removeprefix("native-layer").split("-")
        old_view = (int(layer_name), pool_name)
    layer, pool = (
        old_view
        if native
        else (
            spec["layers"],
            "last"
            if mode == "repeat-target"
            else spec["pooling"]
            if mode in {"marked-context", "whole-message"}
            else "last-token",
        )
    )
    contract = contract_for(
        old_root,
        model,
        layer,
        pool,
        instruction="" if native else instruction(0 if model == 4 else model),
    )
    if backend is None:
        backend = LocalEmbeddingEncoder(
            str(Path(old_root) / "models" / str(model)),
            contract,
            threads=threads,
            batch_size=batch_size,
            max_tokens=512,
        )
    else:
        backend.contract = contract
    return TargetReadoutEncoder(
        backend, mode="native" if native else mode, cache_entries=0
    )


def assess(rows, queries, protos, suffix_access):
    scores = unit(queries) @ unit(protos).T
    results, margins, changes = {}, {}, {}
    for kind in sorted({r["kind"] for r in rows}):
        ids = [i for i, r in enumerate(rows) if r["kind"] == kind]
        correct, margin = [], []
        for i in ids:
            pair = next(j for j, p in enumerate(PAIRS) if p[0] == rows[i]["expression"])
            gold = rows[i]["gold"]
            if gold < 0:
                continue
            s = scores[i, 2 * pair : 2 * pair + 2]
            correct.append(float(s[gold] > s[1 - gold]))
            margin.append(float(s[gold] - s[1 - gold]))
        results[kind] = dict(
            n=len(correct),
            accuracy=float(np.mean(correct)) if correct else None,
            margin=float(np.mean(margin)) if margin else None,
        )
        margins[kind] = margin
    useful, irrelevant, relative, cosine, neutral_correct = [], [], [], [], []
    for expression, *_ in PAIRS:
        ids = {
            k: [
                i
                for i, r in enumerate(rows)
                if r["expression"] == expression and r["kind"] == k
            ]
            for k in ("suffix", "neutral", "irrelevant")
        }
        n, i = ids["neutral"][0], ids["irrelevant"][0]
        pair = next(j for j, p in enumerate(PAIRS) if p[0] == expression)
        sl = slice(2 * pair, 2 * pair + 2)
        baseline = scores[n, sl]
        irr = scores[i, sl]
        irrelevant.append(abs(float((irr[0] - irr[1]) - (baseline[0] - baseline[1]))))
        for q in ids["suffix"]:
            gold = rows[q]["gold"]
            s = scores[q, sl]
            useful.append(
                float((s[gold] - s[1 - gold]) - (baseline[gold] - baseline[1 - gold]))
            )
            neutral_correct.append(float(baseline[gold] > baseline[1 - gold]))
            relative.append(
                float(
                    np.linalg.norm(queries[q] - queries[n])
                    / max(np.linalg.norm(queries[n]), 1e-12)
                )
            )
            cosine.append(float(1 - unit(queries[q]) @ unit(queries[n])))
    checks = dict(
        structural_suffix_access=suffix_access is True,
        suffix_accuracy=results["suffix"]["accuracy"] >= 0.6,
        neutral_accuracy_gain=results["suffix"]["accuracy"]
        - float(np.mean(neutral_correct))
        >= 0.1,
        useful_margin_exceeds_irrelevant=float(np.mean(useful))
        > float(np.mean(irrelevant)),
        target_switching=results["switch"]["accuracy"] > 0.5,
    )
    changes = dict(
        mean_relative_l2=float(np.mean(relative)),
        mean_cosine_distance=float(np.mean(cosine)),
        mean_useful_margin_gain=float(np.mean(useful)),
        mean_absolute_irrelevant_margin_change=float(np.mean(irrelevant)),
        neutral_pair_accuracy=float(np.mean(neutral_correct)),
    )
    return dict(
        eligible=all(checks.values()), checks=checks, metrics=results, changes=changes
    )


def run(root, old_root, model, threads=1, batch_size=16, modes=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    clock_path = root / ("highwidth-tier.json" if model >= 3 else "primary-tier.json")
    if not clock_path.exists():
        raise ValueError("Record an absolute tier start/deadline before inference")
    tier = json.loads(clock_path.read_text())
    deadline = datetime.fromisoformat(tier["deadline"]).timestamp()
    rows, definitions = fixtures()
    report = dict(
        model=model,
        authored=True,
        development_only=True,
        fixture_hash=digest([rows, definitions]),
        expressions=len(PAIRS),
        views={},
    )
    backend = None
    if modes and (model < 3 or not set(modes) <= set(MODES)):
        raise ValueError(
            "Restricted candidate runs are reserved for bounded high-width tiers"
        )
    for mode in modes or MODES:
        if time.time() >= deadline:
            report["views"][mode] = dict(
                status="BLOCKED_RESOURCE", reason="Absolute inference deadline"
            )
            continue
        encoder = make_encoder(old_root, model, mode, threads, batch_size, backend)
        backend = encoder.backend
        backend.inference_deadline = deadline
        start = time.perf_counter()
        try:
            queries = encoder.encode_records(rows)[0]
            protos = encoder.encode_records(definitions, role="document")[0]
        except ValueError as error:
            if mode != "eos":
                raise
            report["views"][mode] = dict(status="UNSUPPORTED", reason=str(error))
            continue
        assessment = assess(rows, queries, protos, encoder.access.suffix_access)
        report["views"][mode] = dict(
            status="COMPLETED",
            **assessment,
            seconds=time.perf_counter() - start,
            space=asdict(encoder.space),
            contract=asdict(encoder.contract),
            access=asdict(encoder.access),
            capabilities=encoder.capabilities(),
        )
        np.savez(
            root / f"visibility-{model}-{mode}.npz", queries=queries, definitions=protos
        )
        save(root / f"visibility-{model}.json", report)
        print(
            model,
            mode,
            json.dumps(
                dict(
                    **assessment,
                    seconds=time.perf_counter() - start,
                )
            ),
            flush=True,
        )
    report["completed_utc"] = datetime.now(timezone.utc).isoformat()
    save(root / f"visibility-{model}.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".semantic/cycle-5")
    p.add_argument("--old-root", default=".semantic/cycle-4")
    p.add_argument("--model", type=int, required=True)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--modes", nargs="+")
    a = p.parse_args()
    run(a.root, a.old_root, a.model, a.threads, a.batch_size, a.modes)
