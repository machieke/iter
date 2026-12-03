"""Independent native 4096D screening and forecasted exact paired-pilot admission."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from perception.contracts import digest
from perception.readout import carrier

from .cycle4_corpus import save
from .cycle5_extract import Data as TrainingData
from .cycle5_visibility import PAIRS
from .cycle6_corpus import sha
from .cycle7_resources import check_lease, sample_processes, start_stamp

MODELS = {
    "qwen": dict(
        path=".semantic/cycle-5/models/4",
        model="Qwen/Qwen3-Embedding-8B",
        revision="1d8ad4ca9b3dd8059ad90a75d4983776a23d44af",
        pooling="last-token",
        family="Qwen3",
        causal=True,
    ),
    "nemotron": dict(
        path=".semantic/cycle-7/highwidth-models/nvidia--Nemotron-3-Embed-8B-BF16",
        model="nvidia/Nemotron-3-Embed-8B-BF16",
        revision="d1f2f25730bbd775b99b29185134bc86653bf2d1",
        pooling="masked-mean",
        family="Ministral3",
        causal=False,
    ),
}


def native_text(row, name, role="query"):
    if role == "document":
        return ("passage: " if name == "nemotron" else "") + row["text"]
    prefix = (
        "query: "
        if name == "nemotron"
        else "Instruct: Represent the contextual meaning of the specified target occurrence.\nQuery: "
    )
    return prefix + carrier(row, "final-token")["text"]


def training_population(root):
    from transformers import AutoTokenizer

    data = TrainingData(".semantic/cycle-5")
    path = Path(root) / "highwidth-inputs.json"
    if path.exists():
        value = json.loads(path.read_text())
        ids = value["indices"]
        if digest([data.rows[i]["id"] for i in ids]) != value["ids_hash"]:
            raise ValueError("High-width paired input population changed")
        return data, ids
    candidates = data.order(0)[:5000].tolist()
    valid = np.ones(len(candidates), bool)
    for name, spec in MODELS.items():
        texts = [native_text(data.rows[i], name) for i in candidates]
        tokenizer = AutoTokenizer.from_pretrained(
            spec["path"], local_files_only=True, trust_remote_code=False
        )
        lengths = np.array(
            [len(x) for x in tokenizer(texts, truncation=False).input_ids]
        )
        valid &= lengths <= 512
    ids = [i for i, okay in zip(candidates, valid) if okay][:1000]
    if len(ids) != 1000:
        raise ValueError("Fewer than 1000 common length-eligible pairs")
    save(
        path,
        dict(
            indices=ids,
            ids_hash=digest([data.rows[i]["id"] for i in ids]),
            input_hash=digest(
                [[data.rows[i][k] for k in ("id", "text", "start", "end")] for i in ids]
            ),
            selection="First 1000 nested seed-0 training rows among 5000 fitting BOTH pinned tokenizers at 512 tokens; label-blind, no truncation",
            excluded_length=int((~valid).sum()),
            candidate_rows=5000,
        ),
    )
    return data, ids


def wait_for_memory(root):
    while True:
        check_lease(root)
        roots = []
        for path in (Path(root) / "jobs").glob("*.json"):
            if path.name.endswith(".lease.json"):
                continue
            job = json.loads(path.read_text())
            if (
                job.get("status") == "RUNNING"
                and start_stamp(job["pid"]) == job["start_stamp"]
            ):
                roots.append(job["pid"])
        memory, _ = sample_processes(roots)
        if memory < 9 * 1024**3:
            return memory
        time.sleep(10)


def make_model(root, name):
    import torch
    from transformers import AutoModel, AutoTokenizer

    spec = MODELS[name]
    path = Path(spec["path"])
    lock = json.loads((path / "asset-lock.json").read_text())
    files = lock.get("files", [])
    for asset in files:
        if sha(path / asset["name"]) != asset["sha256"]:
            raise ValueError("Pinned high-width asset changed")
    memory = wait_for_memory(root)
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, padding_side="left"
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model, loading = AutoModel.from_pretrained(
        path,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
        output_loading_info=True,
    )
    if (
        loading.get("missing_keys")
        or loading.get("mismatched_keys")
        or loading.get("error_msgs")
    ):
        raise ValueError(
            "Pinned high-width checkpoint has incomplete backbone weights: "
            + str(loading)
        )
    unsupported = [
        key
        for key in loading.get("unexpected_keys", [])
        if not key.endswith("lm_head.weight")
    ]
    if unsupported:
        raise ValueError(
            "Unaccounted checkpoint tensors outside the selected backbone: "
            + str(unsupported)
        )
    model.eval()
    if bool(getattr(model.config, "is_causal", True)) != spec["causal"]:
        raise ValueError("Pinned model causal-attention configuration mismatch")
    identity = dict(
        **spec,
        width=4096,
        encoder_dtype="bfloat16",
        stored_dtype="float32",
        score_dtype="float64",
        quantization="No weight quantizer; explicit BF16 execution identity, not interchangeable with prior FP32 views",
        transformers=__import__("transformers").__version__,
        torch=torch.__version__,
        carrier="json-occurrence-readout-v1",
        query_instruction=(
            "query: "
            if name == "nemotron"
            else "Instruct: Represent the contextual meaning of the specified target occurrence.\nQuery: "
        ),
        document_instruction="passage: " if name == "nemotron" else "",
        pooling_accumulation_dtype="float32",
        max_tokens=512,
        attention_adapter="Explicit 4D bidirectional padding mask for noncausal config; explicit padding-aware positions; no remote code",
        threads=4,
        preload_aggregate_rss=memory,
        asset_lock_sha256=sha(path / "asset-lock.json"),
        checkpoint_loading={
            k: sorted(v) if isinstance(v, set) else v for k, v in loading.items()
        },
        causal_suffix_access=(
            "complete-context final token, not bidirectional late chunking"
            if spec["causal"]
            else "bidirectional mean over explicit occurrence carrier"
        )
    )

    def encode(rows, role="query"):
        check_lease(root)
        texts = [native_text(r, name, role) for r in rows]
        inputs = tokenizer(texts, padding=True, truncation=False, return_tensors="pt")
        if inputs.input_ids.shape[1] > 512:
            raise ValueError(
                "High-width input exceeds 512 tokens; no silent truncation"
            )
        started = time.monotonic()
        audit_path = Path(root) / "highwidth" / name / "forwards.jsonl"
        with audit_path.open("a") as f:
            f.write(
                json.dumps(
                    dict(
                        event="start",
                        epoch=time.time(),
                        rows=len(rows),
                        tokens=int(inputs.attention_mask.sum()),
                        role=role,
                        input_hash=digest(rows),
                    )
                )
                + "\n"
            )
        with torch.inference_mode():
            arguments = dict(inputs)
            arguments["position_ids"] = (inputs.attention_mask.cumsum(1) - 1).clamp(
                min=0
            )
            if not spec["causal"]:
                # Explicit key visibility makes bidirectional semantics clear.
                # The miniature runtime audit confirmed that default and this
                # explicit mask both expose suffix evidence in Transformers 5.3.
                arguments["attention_mask"] = (
                    inputs.attention_mask[:, None, None, :]
                    .bool()
                    .expand(-1, 1, inputs.input_ids.shape[1], -1)
                )
            hidden = model(**arguments, use_cache=False).last_hidden_state
            if spec["pooling"] == "last-token":
                positions = (
                    inputs.attention_mask.shape[1]
                    - 1
                    - torch.flip(inputs.attention_mask, dims=[1]).argmax(1)
                )
                value = hidden[torch.arange(len(rows)), positions]
            else:
                mask = inputs.attention_mask[:, :, None]
                value = (hidden.float() * mask).sum(1) / mask.sum(1)
            value = torch.nn.functional.normalize(value.float(), dim=1).cpu().numpy()
        with audit_path.open("a") as f:
            f.write(
                json.dumps(
                    dict(
                        event="complete",
                        epoch=time.time(),
                        rows=len(rows),
                        seconds=time.monotonic() - started,
                        vector_hash=digest(value.tolist()),
                    )
                )
                + "\n"
            )
        return value, time.monotonic() - started, int(inputs.attention_mask.sum())

    return encode, identity, tokenizer


def screening(root, name):
    root = Path(root)
    directory = root / "highwidth" / name
    directory.mkdir(parents=True, exist_ok=True)
    encode, identity, tokenizer = make_model(root, name)
    rows = []
    prototypes = []
    labels = []
    for expression, a, b, ca, cb in PAIRS[:8]:
        for definition in (a, b):
            prototypes.append(
                dict(text=expression + ": " + definition, start=0, end=len(expression))
            )
        for gold, suffix in enumerate((ca, cb)):
            text = expression + " was mentioned. " + suffix
            rows.append(dict(text=text, start=0, end=len(expression)))
            labels.append(gold)
    q, qs, qt = encode(rows[:1])
    queries = [q[0]]
    seconds = qs
    tokens = qt
    for row in rows[1:]:
        values, elapsed, t = encode([row])
        queries.append(values[0])
        seconds += elapsed
        tokens += t
    proto = []
    for row in prototypes:
        values, elapsed, t = encode([row], "document")
        proto.append(values[0])
        seconds += elapsed
        tokens += t
    queries = np.array(queries)
    proto = np.array(proto)
    np.savez(
        directory / "screen-vectors.npz",
        queries=queries,
        prototypes=proto,
        labels=labels,
    )
    correct = []
    suffix_delta = []
    for i in range(len(rows)):
        pair = i // 2
        scores = queries[i] @ proto[2 * pair : 2 * pair + 2].T
        correct.append(int(scores.argmax()) == labels[i])
    for i in range(0, len(rows), 2):
        suffix_delta.append(float(np.linalg.norm(queries[i] - queries[i + 1])))
    text = "The bank is near the river bank."
    switches = [
        dict(text=text, start=text.index("bank"), end=text.index("bank") + 4),
        dict(text=text, start=text.rindex("bank"), end=text.rindex("bank") + 4),
    ]
    # Validate authored offsets, then compare identical context, different target.
    if any(r["text"][r["start"] : r["end"]] != "bank" for r in switches):
        raise ValueError("Screen occurrence mismatch")
    switched, elapsed, t = encode(switches)
    seconds += elapsed
    tokens += t
    alone, elapsed, t = encode([rows[0]])
    seconds += elapsed
    tokens += t
    prefix = "Extra context. " * 20
    padded, elapsed, t = encode(
        [
            rows[0],
            dict(text=prefix + rows[1]["text"], start=len(prefix), end=len(prefix) + 4),
        ]
    )
    seconds += elapsed
    tokens += t
    padding_error = float(np.max(abs(alone[0] - padded[0])))
    target_delta = float(np.linalg.norm(switched[0] - switched[1]))
    collision = max(float(proto[i] @ proto[i + 1]) for i in range(0, len(proto), 2))
    training, ids = training_population(root)
    lengths = [
        len(tokenizer(native_text(training.rows[i], name)).input_ids) for i in ids
    ]
    eligible = [j for j, n in enumerate(lengths) if n <= 512]
    # Do not silently replace over-budget members of the exact pilot population.
    picked = sorted(set(int(v) for v in np.linspace(0, len(eligible) - 1, 16)))
    ordered = sorted(eligible, key=lambda j: (lengths[j], j))
    sample = [ordered[j] for j in picked]
    timings = []
    sample_values = []
    for j in sample:
        value, elapsed, t = encode([training.rows[ids[j]]])
        timings.append(elapsed)
        sample_values.append(value[0])
        tokens += t
    np.savez(directory / "throughput.npz", indices=sample, vectors=sample_values)
    validity = bool(
        np.mean(correct) >= 0.75
        and min(suffix_delta) > 1e-5
        and target_delta > 1e-5
        and collision < 0.99999
        and padding_error <= 0.001
    )
    report = dict(
        identity=identity,
        status="PASS" if validity else "FAIL",
        scope="Authored visibility/engineering screen; not semantic quality confirmation",
        suffix_accuracy=float(np.mean(correct)),
        suffix_deltas=suffix_delta,
        target_switch_delta=target_delta,
        padding_max_abs_error=padding_error,
        padding_threshold=0.001,
        maximum_same_alias_prototype_cosine=collision,
        screen_seconds=seconds,
        screen_rows=len(rows),
        screen_prototypes=len(prototypes),
        throughput_sample_rows=len(sample),
        throughput_seconds=timings,
        mean_seconds_per_row=float(np.mean(timings)),
        pilot_training_ids_hash=digest([training.rows[i]["id"] for i in ids]),
        pilot_rows=len(ids),
        over_budget_pilot_rows=len(ids) - len(eligible),
        tokens=tokens,
        strict_fp32_reference_eligibility="Not established; BF16 is a separate encoder identity",
    )
    save(directory / "screen.json", report)
    print(json.dumps(report), flush=True)


def pilot(root, name):
    root = Path(root)
    directory = root / "highwidth" / name
    screens = {
        m: json.loads((root / "highwidth" / m / "screen.json").read_text())
        for m in MODELS
    }
    admission_path = root / "highwidth" / "admission-1000.json"
    hashes = {m: sha(root / "highwidth" / m / "screen.json") for m in MODELS}
    if admission_path.exists():
        admission = json.loads(admission_path.read_text())
        if admission["screen_hashes"] != hashes:
            raise ValueError("Joint high-width admission inputs changed")
    else:
        deadline, _ = check_lease(root)
        forecast = (
            sum(r["mean_seconds_per_row"] * 1000 * 1.5 for r in screens.values()) + 600
        )
        allowed = (
            all(
                r["status"] == "PASS" and r["over_budget_pilot_rows"] == 0
                for r in screens.values()
            )
            and forecast < deadline - time.time()
        )
        admission = dict(
            status="ADMITTED" if allowed else "RESOURCE_OR_VISIBILITY_BLOCKED",
            joint_forecast_seconds=forecast,
            available_seconds=deadline - time.time(),
            exact_pairs=1000,
            independent_families=True,
            screen_hashes=hashes,
            admission_epoch=time.time(),
        )
        save(admission_path, admission)
    if admission["status"] != "ADMITTED":
        return
    encode, identity, _ = make_model(root, name)
    data, ids = training_population(root)
    vectors = np.lib.format.open_memmap(
        directory / "pilot-1000.npy", mode="w+", dtype=np.float32, shape=(1000, 4096)
    )
    old = np.load(directory / "throughput.npz")
    completed = set(map(int, old["indices"]))
    vectors[old["indices"]] = old["vectors"]
    started = time.monotonic()
    for j, i in enumerate(ids):
        if j in completed:
            continue
        values, _, _ = encode([data.rows[i]])
        vectors[j] = values[0]
        completed.add(j)
        if len(completed) % 50 == 0:
            vectors.flush()
            save(
                directory / "pilot-progress.json",
                dict(
                    completed=sorted(completed),
                    expected=1000,
                    seconds=time.monotonic() - started,
                ),
            )
            print(name, len(completed), flush=True)
    vectors.flush()
    save(
        directory / "pilot-1000.json",
        dict(
            status="COMPLETED",
            identity=identity,
            pairs=1000,
            training_ids_hash=digest([data.rows[i]["id"] for i in ids]),
            vectors_sha256=sha(directory / "pilot-1000.npy"),
            seconds=time.monotonic() - started,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["screen", "pilot"])
    p.add_argument("model", choices=list(MODELS))
    p.add_argument("--root", default=".semantic/cycle-7")
    a = p.parse_args()
    dict(screen=screening, pilot=pilot)[a.stage](a.root, a.model)
