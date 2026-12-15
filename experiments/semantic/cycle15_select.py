"""Freeze development-only selection, models and executable source before regression."""

import copy
import json
import subprocess
from pathlib import Path
from perception.integrated_profile import load_profile
from .cycle15_runtime import configuration
from .cycle15_common import ROOT, OLD, PUBLIC, paired
from .cycle15_gates import select, CONTRACT
from .cycle11_evaluate import aggregate
from .cycle4_corpus import save
from .cycle8_corpus import sha


def run():
    controls = json.loads(
        (ROOT / "development-audit-v15-gold/controls.json").read_text()
    )
    independent = json.loads(
        (ROOT / "development-independent-v151/results.json").read_text()
    )
    joint = json.loads((ROOT / "development-joint-v151/results.json").read_text())
    records = [*controls["records"], *independent["records"], *joint["records"]]
    summary = aggregate(records, "arm", ["trigger", "argument", "role", "grouping"])
    for arm, s in summary.items():
        values = [r for r in records if r["arm"] == arm]
        s["failures"] = sum(
            bool(r.get("failure")) or r.get("pending", 0) > 0 for r in values
        )
        s["seconds"] = sum(r.get("seconds", 0) for r in values)
    winner, comparator = select(summary)
    paths = {
        **independent["profiles"],
        **joint["profiles"],
        "reference": str((PUBLIC / "cycle-15-baseline-profile.json").resolve()),
        "context-10-0/independent": str(
            (OLD / "role-development/profiles/context-10-0-independent.json").resolve()
        ),
    }
    frozen = ROOT / "frozen-profiles"
    frozen.mkdir(parents=True, exist_ok=False)
    profiles = {}
    for name in ["reference", comparator, winner]:
        source = Path(paths[name])
        value = json.loads(source.read_text())
        for artifact in value["artifacts"].values():
            p = Path(artifact["path"])
            artifact["path"] = str(
                (p if p.is_absolute() else source.parent / p).resolve()
            )
        path = frozen / (name.replace("/", "-") + ".json")
        save(path, value)
        profiles[name] = str(path.resolve())
    cfg = configuration(ROOT, profiles[winner])
    loaded = load_profile(cfg)
    effective = copy.deepcopy(json.loads(Path(profiles[winner]).read_text()))
    for value in effective["artifacts"].values():
        import os

        value["path"] = os.path.relpath(value["path"], PUBLIC)
    save(PUBLIC / "cycle-15-effective-profile.json", effective)
    save(
        PUBLIC / "cycle-15-model-lock.json",
        dict(
            fits=json.loads((ROOT / "role-fits/fits.json").read_text()),
            matched_training=json.loads(
                (ROOT / "matched-features/receipt.json").read_text()
            ),
            selected_profile_id=loaded["id"],
            selected_artifacts=effective["artifacts"],
            scores="Uncalibrated evidence; no independently reviewed calibration labels",
        ),
    )
    save(
        PUBLIC / "cycle-15-candidate-lock.json",
        dict(
            policies=["entity", "registered"],
            scope="same_sentence",
            ranking="absolute token distance then token index",
            head_cap=32,
            output_cap=8,
            global_policy=effective["pipeline"],
            role_policy=effective["role_local"],
            composition_cap=16,
            composition_scope="current trigger/view",
            composition_causal_losses_on_learned_path=0,
            exact_limit=4096,
            beam_width=8,
            alternatives="top two role labels, unattached/unresolved, coexisting top-two option if both scores>.5",
            higher_cap_diagnostic=False,
        ),
    )
    save(
        PUBLIC / "cycle-15-encoder-lock.json",
        dict(
            inherited_baseline=effective,
            token_cache="Pinned Cycle14 development/train arrays verified before reuse; no encoder/layer/pooling change",
            feature_widths=[188, 4156],
            native_token_width=1024,
            new_fit_forwards=0,
            representation="60 unchanged syntax/local features plus four 32-value block means versus four native 1024-value blocks",
        ),
    )
    hashes = {
        str(p): sha(p)
        for p in [
            *Path("perception").glob("*.py"),
            *Path("experiments/semantic").glob("cycle15*.py"),
            Path("tools/semantic_atoms.py"),
            Path("utils.py"),
            Path("iter.metta"),
        ]
    }
    result = dict(
        selected=winner,
        comparator=comparator,
        operational_reference="reference",
        selected_profile=profiles[winner],
        profile_id=loaded["id"],
        profiles=profiles,
        base="1e31771663d97d7bea89ddf5238a141cf2b51b28",
        selection_source_revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        source_hashes=hashes,
        profile_hashes={k: sha(v) for k, v in profiles.items()},
        gates=CONTRACT,
        summary=summary,
        development_statistics={
            k: paired(records, comparator, winner, k)
            for k in ["argument", "role", "grouping"]
        },
        selection_rule="Development grouping, argument/role point NI -2pp, no native failures; role F1/fewer stages/cost ties. Strongest declared frozen comparator by corrected grouping.",
        fresh_confirmation="UNAVAILABLE_FRESH_COHORT",
        calibration="BLOCKED_ANNOTATION",
        default_enabled=False,
        promotion_enabled=False,
        semantic_scope="UP predicate/head components; authored full-scope answer gate is separate and may fail even when source-qualified component publication completes.",
    )
    save(PUBLIC / "cycle-15-selection.json", result)
    save(
        PUBLIC / "cycle-15-calibration-lock.json",
        dict(
            status="BLOCKED_ANNOTATION",
            reviewed_messages=0,
            reviewed_sequences=0,
            attachment_threshold=0,
            role_utility_scale=0.25,
            role_pair_factor=0.1,
            multilabel_role_threshold=0.5,
            relation_threshold=0,
            scores="Uncalibrated ridge evidence; thresholds are decision policies, not probability calibration",
            final_access=False,
        ),
    )
    print(
        json.dumps(
            dict(
                selected=winner,
                comparator=comparator,
                profile_id=loaded["id"],
                summary=summary,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    run()
