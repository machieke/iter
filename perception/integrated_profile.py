"""Strict, portable, versioned integrated perception configuration. No fallback."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

from .atomspace import canonical, identity, variable as V

PIPELINE = dict(
    selection="high-recall",
    span_budget=512,
    selector="greedy",
    selected_budget=64,
    selection_factor=0.25,
    composition="joint",
    identity_policy="selected",
    antecedent_limit=16,
    relation_policy="global",
    neighborhood_budget=256,
    neighborhood_fanout=16,
    policy="fifo",
    feedback=True,
    use_priors=False,
    predicate_features="linear",
)
ENCODER = dict(
    max_tokens=512,
    overlap=64,
    width=1024,
    layer="24",
    pooling="mean-prefix",
    model="BAAI/bge-m3",
    revision="5617a9f61b028005a4858fdac845db406aefb181",
    normalization="l2-after-pooling",
    precision="float32",
    transform_id="original",
    token_cache_bytes=128 * 1024**2,
    max_source_tokens=8192,
)
TOP = {
    "schema_version",
    "database",
    "atom_socket",
    "atomspace",
    "integrated_profile",
    "encoder_output",
    "resource_root",
    "budget_seconds",
    "max_operations",
    "context_output_chars",
    "worker_python",
    "trace_path",
    "max_pending",
    "max_message_chars",
    "worker_lifetime_seconds",
    "_directory",
}
PINNED = {
    "selector": "c9a42fa984dabc54db9a998daf863e989d4f4946aee209abfbb061becf30bf81",
    "predicate": "f2b16d78b3c868304e9b805f73bfdf5091a8f4486dfd2ca381c49091461d1345",
    "encoder": "1645c568d2f09eaebe3ba617f7e0ce204286eb8f3894378f165137dddc138ee5",
}


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def keys(value, required):
    if not isinstance(value, dict):
        raise ValueError("CONFIGURATION: object required")
    if set(value) != set(required):
        raise ValueError(
            "CONFIGURATION: missing/unknown keys: "
            + str(sorted(set(value) ^ set(required)))
        )


def finite(value, low, high):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or not low <= value <= high
    ):
        raise ValueError("CONFIGURATION: nonfinite/out-of-bound value")


def load_profile(config):
    from .integration import config_path
    import numpy as np

    if (
        set(config) - TOP
        or config.get("atomspace") != {"cycle14": True}
        or config.get("schema_version") != 1
    ):
        raise ValueError(
            "CONFIGURATION: integrated profile has unknown top-level/atomspace options"
        )
    for key in [
        "integrated_profile",
        "atom_socket",
        "database",
        "encoder_output",
        "resource_root",
    ]:
        if not isinstance(config.get(key), str) or not config[key]:
            raise ValueError("CONFIGURATION: required path " + key)
    finite(config.get("budget_seconds", 30), 10, 120)
    for key, default, low, high in [
        ("max_operations", 32, 1, 128),
        ("max_pending", 64, 1, 256),
        ("max_message_chars", 12000, 1, 32000),
        ("worker_lifetime_seconds", 1800, 30, 3600),
        ("context_output_chars", 3500, 512, 12000),
    ]:
        value = config.get(key, default)
        finite(value, low, high)
        if type(value) is not int:
            raise ValueError("CONFIGURATION: integer bound required")
    location = config_path(config, "integrated_profile").resolve()
    requested = json.loads(location.read_text())
    cycle19 = requested.get("schema_version") == 7 and str(
        requested.get("name", "")
    ).startswith("cycle19-")
    cycle18 = (
        cycle19
        or requested.get("schema_version") == 6
        and str(requested.get("name", "")).startswith("cycle18-")
    )
    cycle17 = (
        cycle18
        or requested.get("schema_version") == 5
        and str(requested.get("name", "")).startswith("cycle17-")
    )
    cycle16 = (
        cycle17
        or requested.get("schema_version") == 4
        and str(requested.get("name", "")).startswith("cycle16-")
    )
    keys(
        requested,
        {"schema_version", "name", "pipeline", "role_local", "encoder", "artifacts"}
        | ({"contracts"} if cycle16 else set()),
    )
    if cycle16:
        keys(
            requested["contracts"],
            {
                "roles",
                "answers",
                "binding",
                "shared_arguments",
                "contextual_references",
            }
            | ({"revision"} if cycle17 else set())
            | ({"admission", "admission_revision"} if cycle18 else set())
            | ({"reference"} if cycle19 else set()),
        )
        c = requested["contracts"]
        if cycle19 and c["reference"] != "native-reference-v19":
            raise ValueError("CONFIGURATION: unknown native reference contract")
        if cycle18 and (
            c["admission"] != "coordinated-referents-v18"
            or c["admission_revision"] != 2
        ):
            raise ValueError("CONFIGURATION: unknown contextual admission contract")
        if cycle17 and c["revision"] != "contextual-revision-v17":
            raise ValueError("CONFIGURATION: unknown contextual revision contract")
        if (
            c["roles"] != "frame-roles-v16"
            or c["answers"] != "native-answers-v16"
            or c["binding"] != "composition-binding-v16"
            or any(
                type(c[k]) is not bool
                for k in ("shared_arguments", "contextual_references")
            )
        ):
            raise ValueError("CONFIGURATION: unknown Cycle16 contract")
    cycle15 = requested["schema_version"] in {2, 3} and requested["name"].startswith(
        "cycle15-"
    )
    if (
        not cycle15
        and not cycle16
        and (
            requested["schema_version"] != 1
            or not requested["name"].startswith("cycle14-")
        )
    ):
        raise ValueError("CONFIGURATION: unknown profile schema/name")
    keys(requested["pipeline"], PIPELINE)
    if requested["pipeline"] != PIPELINE:
        raise ValueError("CONFIGURATION: unsupported integrated pipeline contract")
    keys(requested["encoder"], ENCODER)
    if requested["encoder"] != ENCODER:
        raise ValueError("CONFIGURATION: incompatible representation/encoder")
    keys(
        requested["role_local"],
        {"selector", "budget", "scorer", "assignment"}
        | ({"candidates", "head_cap", "output_cap", "decision"} if cycle15 else set()),
    )
    role = requested["role_local"]
    if (
        role["selector"] != "syntax"
        or role["budget"] != 64
        or role["scorer"]
        not in (
            {"contextual", "full"} if cycle15 else {"frozen", "syntax", "contextual"}
        )
        or role["assignment"] not in {"independent", "joint"}
    ):
        raise ValueError("CONFIGURATION: unknown role-local contract")
    if cycle15 and (
        role["candidates"] not in {"entity", "registered"}
        or role["head_cap"] != 32
        or role["output_cap"] != 8
        or role["decision"] not in {"historical", "alternatives"}
    ):
        raise ValueError("CONFIGURATION: unsupported Cycle15 admission/assignment")
    required = {"selector", "predicate", "encoder"} | (
        {"role"} if role["scorer"] != "frozen" else set()
    )
    if "relation_evidence" in requested["artifacts"]:
        required.add("relation_evidence")
    if set(requested["artifacts"]) != required:
        raise ValueError("CONFIGURATION: missing/unknown model artifact")
    paths = {}
    for key, entry in requested["artifacts"].items():
        keys(entry, {"path", "sha256"})
        if not isinstance(entry["path"], str) or len(entry["sha256"]) != 64:
            raise ValueError("CONFIGURATION: artifact path/hash")
        if key in PINNED and entry["sha256"] != PINNED[key]:
            raise ValueError(
                "CONFIGURATION: incompatible pinned reference artifact " + key
            )
        path = Path(entry["path"])
        path = path if path.is_absolute() else location.parent / path
        path = path.resolve()
        target = path / "asset-lock.json" if key == "encoder" else path
        if sha(target) != entry["sha256"]:
            raise ValueError("CONFIGURATION: artifact hash mismatch " + key)
        paths[key] = path
        if key != "encoder":
            with np.load(path, allow_pickle=False) as data:
                for name in ["mean", "scale", "weight"]:
                    if not np.isfinite(data[name]).all():
                        raise ValueError("CONFIGURATION: nonfinite model parameter")
                if np.any(data["scale"] <= 0):
                    raise ValueError("CONFIGURATION: invalid feature scale")
                if key != "selector" and (
                    not len(data["classes"])
                    or len(set(map(str, data["classes"]))) != len(data["classes"])
                ):
                    raise ValueError("CONFIGURATION: empty/duplicate model classes")
                if key == "selector" and (
                    data["mean"].shape != (46,)
                    or data["scale"].shape != (46,)
                    or data["weight"].shape != (47,)
                    or not bool(data["contextual"])
                ):
                    raise ValueError("CONFIGURATION: selector dimensions/context")
                if key == "predicate" and (
                    data["mean"].shape != (398,)
                    or data["scale"].shape != (398,)
                    or data["weight"].shape != (398, len(data["classes"]))
                    or str(data["mode"]) != "linear"
                ):
                    raise ValueError("CONFIGURATION: predicate dimensions/mode")
                if key == "role":
                    width = (
                        4156
                        if role["scorer"] == "full"
                        else 188
                        if role["scorer"] == "contextual"
                        else 60
                    )
                    if (
                        data["mean"].shape != (width,)
                        or data["scale"].shape != (width,)
                        or data["weight"].shape != (width + 1, len(data["classes"]))
                        or data["attach_weight"].shape != (width + 1,)
                        or not np.isfinite(data["attach_weight"]).all()
                        or bool(data["contextual"])
                        != (role["scorer"] in {"contextual", "full"})
                    ):
                        raise ValueError("CONFIGURATION: role dimensions/context")
                if key == "relation_evidence" and (
                    data["mean"].shape != (462,)
                    or data["scale"].shape != (462,)
                    or data["weight"].shape != (462, len(data["classes"]))
                    or str(data["mode"]) != "linear"
                ):
                    raise ValueError("CONFIGURATION: evidence dimensions/mode")
    encoder_lock = json.loads((paths["encoder"] / "asset-lock.json").read_text())
    if (
        encoder_lock["spec"]["model_id"] != ENCODER["model"]
        or encoder_lock["spec"]["revision"] != ENCODER["revision"]
    ):
        raise ValueError("CONFIGURATION: encoder identity")
    effective = copy.deepcopy(requested)
    for key, entry in effective["artifacts"].items():
        entry.pop("path")
    profile_id = identity(
        "executed-profile-v19"
        if cycle19
        else "executed-profile-v18"
        if cycle18
        else "executed-profile-v17"
        if cycle17
        else "executed-profile-v16"
        if cycle16
        else "executed-profile-v15"
        if cycle15
        else "executed-profile-v14",
        effective,
    )
    return dict(
        id=profile_id, effective=effective, paths=paths, requested_path=str(location)
    )


def publish_profile(space, profile):
    current = read_profile(space)
    if current and current["id"] != profile["id"]:
        raise ValueError("PROFILE_CHANGE_REQUIRES_EXPLICIT_INVALIDATION")
    atom = [
        "Proposal",
        profile["id"],
        "EXECUTED_PROFILE",
        "runtime",
        canonical(profile["effective"]),
        "OPERATIONAL_NOT_SUPPORT",
    ]
    space.apply(
        identity("activate-profile", profile["id"]), [atom, ["Active", profile["id"]]]
    )


def read_profile(space):
    rows = space.query(
        [
            ",",
            [
                "Proposal",
                V("p"),
                "EXECUTED_PROFILE",
                "runtime",
                V("json"),
                "OPERATIONAL_NOT_SUPPORT",
            ],
            ["Active", V("p")],
        ],
        [V("p"), V("json")],
        2,
    )
    if len(rows) > 1:
        raise ValueError("Multiple executed profiles")
    return dict(id=rows[0][0], effective=json.loads(rows[0][1])) if rows else None


def build_pipeline(space, config, profile=None):
    from .integration import config_path
    from .integrated_grounding import IntegratedPipeline
    from .lazy_encoder import LazyContextEncoder

    p = profile or load_profile(config)
    pipeline = IntegratedPipeline(
        space,
        profile=p,
        selection_model=p["paths"]["selector"],
        predicate_model=p["paths"]["predicate"],
        **p["effective"]["pipeline"],
    )
    pipeline.encoder = LazyContextEncoder(
        p["paths"]["encoder"],
        config_path(config, "encoder_output"),
        config_path(config, "resource_root"),
        verification=True,
    )
    return pipeline, p
