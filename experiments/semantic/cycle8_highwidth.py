"""Separate high-width resource plan; no unadmitted 8B forward or partial-fit claim."""

from pathlib import Path

from perception.contracts import digest

from .cycle4_corpus import save
from .cycle5_extract import Data
from .cycle8_data import read


def plan(root=".semantic/cycle-8"):
    root = Path(root)
    data = Data(".semantic/cycle-5")
    pairs = [data.rows[int(i)]["id"] for i in data.order(0)[:50000]]
    rows = []
    for n in (1000, 5000, 10000, 25000, 50000):
        rows.append(
            dict(
                pairs=n,
                pair_hash=digest(pairs[:n]),
                status="RESOURCE_BLOCKED",
                reason="Independent cumulative tier not admitted; 1k measured Cycle 7 forecast already exceeds the entire main six-hour neural window",
                minimum_vector_bytes=2 * n * 4096 * 4,
                complete_pair_forecast_seconds=30332.98 * n / 1000,
                forecast_scope="Linear scaling of prior complete 1k measured throughput; requires a new length-stratified pilot before any larger admission",
            )
        )
    result = dict(
        models=["Qwen/Qwen3-Embedding-8B", "nvidia/Nemotron-3-Embed-8B-BF16"],
        native_contracts={
            name: read("highwidth/" + name + "/screen", ".semantic/cycle-7")["identity"]
            for name in ("qwen", "nemotron")
        },
        width=4096,
        stages=rows,
        exact_pair_ids_hash=digest(pairs),
        pair_source="Cycle 5 fixed training order seed 0; no semantic final labels",
        prior_admission=read("highwidth/admission-1000", ".semantic/cycle-7"),
        cumulative_budget_policy="A separately authorized, feasible cumulative deadline is written once; re-opening checkpoints cannot reset or extend it",
        authorization="No paid GPU/API authorization; no new high-width execution admitted in Cycle 8",
        cpu_plan=dict(
            minimum_complete_1k_forecast_hours=30332.98 / 3600,
            proposed_wall_hours=14,
            safety_factor=1.5,
            verification_reserve_seconds=600,
            ram_bytes=32 * 1024**3,
            requires_independent_host_admission=True,
        ),
        gpu_plan=dict(
            status="UNAUTHORIZED",
            requirements=[
                "Explicit cost ceiling and authorized GPU host",
                "Both pinned full native widths, exact pair IDs and source roles",
                "New length-stratified throughput and peak memory pilot",
                "Complete-stage forecast including all controls and verification",
            ],
        ),
        padding_screen=dict(
            tolerance=0.001,
            preserved_failures=dict(qwen_bf16=0.0014491, nemotron=0.0004643),
            diagnosis=[
                "Unpadded single-item reference at each length stratum",
                "Compare left/right padding with tokenizer masks and explicit position IDs",
                "Verify target visibility, target switch, last non-pad pooling and prototype collisions",
                "Repeat complete paired screen in FP32 before considering a changed precision contract",
                "Lock a new precision contract before downstream fitting; do not alter tolerance after final results",
            ],
            status="DEFERRED_SEPARATE_TIER",
        ),
        resume_contract=dict(
            implementation="perception/paired_checkpoint.py",
            atomic_write="Fsync array temp then atomic rename; fsync immutable completion record then atomic rename",
            identity_fields=[
                "pair_ids",
                "models",
                "width",
                "precision",
                "budget_seconds",
            ],
            orphans="Uncommitted arrays never count as completed shards; inspect and remove only after checksum audit",
            completion="Both full native model vectors for every exact stage pair; no partial fit",
            model_loading_cost_included=True,
        ),
        higher_widths=dict(
            widths=[5120, 5376],
            status="DEFERRED",
            requirements="Independent family/license verification and complete resource admission",
        ),
    )
    # Use the recorded primary pair rather than infer an identity from model names.
    prior = result["prior_admission"]
    result["prior_admission_identity_hash"] = digest(prior)
    save(root / "highwidth-plan.json", result)
    save("docs/semantic-perception/cycle-8-highwidth-admission-resume.json", result)


if __name__ == "__main__":
    plan()
