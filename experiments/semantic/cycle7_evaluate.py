"""Fresh source-only retrieval, conditioning selection, and seed-averaged map gates."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from perception.representations import unit
from perception.spectral import Spectrum

from .cycle4_corpus import save
from .cycle4_metrics import balanced_weights
from .cycle5_extract import Cache
from .cycle5_extract import Data as TrainingData
from .cycle6_corpus import sha
from .cycle6_extract import MODES
from .cycle7_alignment import matrices, spectrum
from .cycle7_extract import Data
from .cycle7_metrics import labeled, paired, ratio_interval


def score(query, prototypes, rows, inventory, query_valid=None, prototype_valid=None):
    started = time.perf_counter()
    query, prototypes = np.asarray(query, float), np.asarray(prototypes, float)
    if not np.isfinite(query).all() or not np.isfinite(prototypes).all():
        raise ValueError("Nonfinite scoring vector")
    if [p["id"] for p in inventory] != sorted(p["id"] for p in inventory):
        raise ValueError("Inventory must implement stable concept-ID ties")
    lookup = {p["id"]: i for i, p in enumerate(inventory)}
    qvalid = np.ones(len(query), bool) if query_valid is None else query_valid
    pvalid = (
        np.ones(len(prototypes), bool) if prototype_valid is None else prototype_valid
    )
    qvalid = qvalid & (np.linalg.norm(query, axis=1) > 0)
    pvalid = pvalid & (np.linalg.norm(prototypes, axis=1) > 0)
    known = np.array([bool(r["targets"]) for r in rows])
    rr = np.full(len(rows), np.nan)
    lexical_rr = rr.copy()
    correct = np.full(len(rows), np.nan)
    global_correct = correct.copy()
    rank = np.full(len(rows), np.nan)
    winner = np.full(len(rows), -1, int)
    lexical_winner = winner.copy()
    gaps = np.zeros(len(rows))
    entropies = np.zeros(len(rows))
    maximum_scores = np.zeros(len(rows))
    prototype = unit(prototypes)
    positions = np.arange(len(inventory))
    for start in range(0, len(query), 64):
        scores = unit(query[start : start + 64]) @ prototype.T
        scores[:, ~pvalid] = -np.inf
        for j, r in enumerate(rows[start : start + 64]):
            i = start + j
            if not qvalid[i]:
                if known[i]:
                    rr[i] = lexical_rr[i] = correct[i] = global_correct[i] = 0
                    rank[i] = np.inf
                continue
            values = scores[j]
            if np.isfinite(values).any():
                winner[i] = int(values.argmax())
                maximum_scores[i] = float(values[winner[i]])
            candidates = [
                lookup[c] for c in r["candidates"] if c in lookup and pvalid[lookup[c]]
            ]
            if candidates:
                ordered = sorted(candidates, key=lambda k: (-values[k], k))
                lexical_winner[i] = ordered[0]
                gaps[i] = (
                    float(values[ordered[0]] - values[ordered[1]])
                    if len(ordered) > 1
                    else 0
                )
                logits = (values[candidates] - values[candidates].max()) / 0.1
                p = np.exp(logits)
                p /= p.sum()
                entropies[i] = -float(np.sum(p * np.log(np.maximum(p, 1e-300))))
            if known[i]:
                gold = [lookup[g] for g in r["targets"]]
                valid_gold = [g for g in gold if pvalid[g]]
                rank[i] = min(
                    (
                        1
                        + int(
                            np.sum(
                                (values > values[g])
                                | ((values == values[g]) & (positions < g))
                            )
                        )
                        for g in valid_gold
                    ),
                    default=np.inf,
                )
                rr[i] = 1 / rank[i]
                lexical_rank = min(
                    (
                        1
                        + sum(
                            values[k] > values[g] or (values[k] == values[g] and k < g)
                            for k in candidates
                        )
                        for g in valid_gold
                        if g in candidates
                    ),
                    default=np.inf,
                )
                lexical_rr[i] = 1 / lexical_rank
                correct[i] = lexical_winner[i] in gold
                global_correct[i] = winner[i] in gold
    weights, groups = balanced_weights(rows, known)
    hubs = np.bincount(winner[winner >= 0], minlength=len(inventory))
    summary = dict(
        observations=len(rows),
        known=int(known.sum()),
        global_mrr=float(np.nanmean(rr)),
        global_r20=float(np.mean(rank[known] <= 20)),
        global_accuracy=float(np.nanmean(global_correct)),
        lexical_mrr=float(np.nanmean(lexical_rr)),
        lexical_macro=float(np.nansum(correct * weights)) if weights.any() else None,
        lexical_micro=float(np.nanmean(correct)),
        macro_groups=groups,
        invalid_queries=int((~qvalid).sum()),
        invalid_prototypes=int((~pvalid).sum()),
        seconds=time.perf_counter() - started,
        hubness_maximum=int(hubs.max()),
        hubness_variance=float(hubs.var()),
        inventory_size=len(inventory),
        arithmetic="float64",
        tie_policy="concept-ID order",
        target_query_encodings=0,
    )
    return dict(
        summary=summary,
        rr=rr,
        rank=rank,
        correct=correct,
        global_correct=global_correct,
        lexical_rr=lexical_rr,
        best=winner,
        lexical_best=lexical_winner,
        gap=gaps,
        entropy=entropies,
        maximum_score=maximum_scores,
        known=known,
    )


class Evaluation:
    def __init__(self, root, final=False):
        self.root = Path(root)
        self.data = Data(root, final)
        self.rows = labeled(self.data.rows, self.data.inventory)
        self.caches = {m: Cache(self.data, m, MODES[m]) for m in range(3)}
        self.vectors = {m: np.asarray(c.array, float) for m, c in self.caches.items()}
        self.complete = {
            m: np.array([i in c.completed for i in range(len(self.data.items))])
            for m, c in self.caches.items()
        }
        self.n = len(self.rows)

    def native(self, model, split, operator=None, mean=None, normalize_first=False):
        ids = [i for i, r in enumerate(self.rows) if r["split"] == split]
        q = self.vectors[model][ids]
        p = self.vectors[model][self.n :]
        if normalize_first:
            q, p = unit(q), unit(p)
        if mean is not None:
            q = q - mean
            p = p - mean
        if operator is not None:
            q = q @ operator
            p = p @ operator
        return score(
            q,
            p,
            [self.rows[i] for i in ids],
            self.data.inventory,
            self.complete[model][ids],
            self.complete[model][self.n :],
        )

    def mapping_vectors(self, entry, split, view="native"):
        identity = entry["identity"]
        source, target = identity["source"], identity["target"]
        for m, key in ((source, "source_space"), (target, "target_space")):
            if identity[key] != self.caches[m].identity["space_id"]:
                raise ValueError("Map representation mismatch")
        if sha(entry["path"]) != entry["sha256"]:
            raise ValueError("Map checksum changed")
        a, b, conditioned, target_operator = matrices(self.root, entry)
        ids = [i for i, r in enumerate(self.rows) if r["split"] == split]
        q = self.vectors[source][ids]
        p = self.vectors[target][self.n :]
        if view == "conditioned" and conditioned is not None:
            sx = spectrum(self.root, source, identity["n"], identity["seed"])
            sy = spectrum(self.root, target, identity["n"], identity["seed"])
            q = (q - sx.mean) @ conditioned
            p = (p - sy.mean) @ target_operator
        else:
            q = q @ a + b
            if view == "conditioned":
                # Scoring factorial: retain the unconditioned fitted map but
                # score its reconstructed target and target prototypes in the
                # same development-selected target metric.
                chosen = json.loads(
                    (self.root / "conditioning-development.json").read_text()
                )[f"{source}-{target}"]
                sy = spectrum(self.root, target, identity["n"], identity["seed"])
                operator = sy.operator(chosen["alpha"], chosen["epsilon"])
                q = (q - sy.mean) @ operator
                p = (p - sy.mean) @ operator
        return q, p, ids

    def mapping(self, entry, split, view="native"):
        q, p, ids = self.mapping_vectors(entry, split, view)
        source, target = entry["identity"]["source"], entry["identity"]["target"]
        return score(
            q,
            p,
            [self.rows[i] for i in ids],
            self.data.inventory,
            self.complete[source][ids],
            self.complete[target][self.n :],
        )


def grid(root):
    evaluation = Evaluation(root)
    root = evaluation.root
    registry = json.loads((root / "map-registry.json").read_text())
    path = root / "conditioning-development-metrics.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for name, entry in registry.items():
        for view in ("conditioned", "native") if "grid-" in name else ("native",):
            key = name + "/" + view
            if key not in results:
                results[key] = dict(
                    identity=entry["identity"],
                    view=view,
                    **evaluation.mapping(entry, "development", view)["summary"],
                )
                save(path, results)
                print(key, results[key]["global_mrr"], flush=True)
    selection = {}
    for source in range(3):
        for target in range(3):
            if source == target:
                continue
            candidates = [
                (k, v)
                for k, v in results.items()
                if v["identity"]["source"] == source
                and v["identity"]["target"] == target
                and v["identity"]["kind"].startswith("grid-")
            ]
            name, best = min(candidates, key=lambda kv: (-kv[1]["global_mrr"], kv[0]))
            selection[f"{source}-{target}"] = dict(
                alpha=best["identity"]["alpha_source"],
                epsilon=best["identity"]["epsilon"],
                view=best["view"],
                selected_grid_cell=name,
                development_mrr=best["global_mrr"],
            )
    save(root / "conditioning-development.json", selection)
    native = {}
    training = TrainingData(".semantic/cycle-5")
    training_ids = training.order(0)[:5000].tolist()
    for model in range(3):
        spec = spectrum(root, model, 5000, 0)
        normalized_spec = Spectrum.fit(
            unit(Cache(training, model, MODES[model]).get(training_ids))
        )
        attempts = {
            "raw": evaluation.native(model, "development")["summary"],
            "centered": evaluation.native(model, "development", mean=spec.mean)[
                "summary"
            ],
        }
        for alpha in (0, 0.25, 0.5, 0.75, 1):
            for eps in (1e-6, 1e-4, 1e-2):
                name = f"tempering-{alpha}-{eps}"
                attempts[name] = evaluation.native(
                    model, "development", spec.operator(alpha, eps), spec.mean
                )["summary"]
        attempts["shrinkage-whitening"] = evaluation.native(
            model, "development", spec.operator(1, 1e-4, shrinkage=0.1), spec.mean
        )["summary"]
        for alpha in (0, 0.5, 1):
            attempts[f"input-l2-centered-tempering-{alpha}"] = evaluation.native(
                model,
                "development",
                normalized_spec.operator(alpha, 1e-4),
                normalized_spec.mean,
                normalize_first=True,
            )["summary"]
        selected = min(attempts, key=lambda k: (-attempts[k]["global_mrr"], k))
        native[str(model)] = dict(
            selected=selected,
            attempts=attempts,
            normalization="raw or training centering, operator, then L2 cosine",
            norm_control="Native cache vectors are unnormalized. Input-L2 controls separately fit covariance on unit-normalized paired training vectors, normalize inputs, center, temper, then normalize again for cosine; no hidden-state prefix called MRL",
        )
    save(root / "native-conditioning-selection.json", native)


def select(root):
    evaluation = Evaluation(root)
    root = evaluation.root
    registry = json.loads((root / "map-registry.json").read_text())
    registry.update(json.loads((root / "learned-map-registry.json").read_text()))
    registry.update(json.loads((root / "control-map-registry.json").read_text()))
    path = root / "map-development-metrics.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for name, entry in registry.items():
        if entry["identity"]["kind"].startswith("grid-"):
            continue
        for view in (
            ("native", "conditioned")
            if entry["identity"]["kind"].startswith("selected-")
            or entry["identity"]["kind"] in {"orthogonal", "scaled", "ridge"}
            else ("native",)
        ):
            key = name + "/" + view
            if key in results:
                continue
            results[key] = dict(
                map=name,
                identity=entry["identity"],
                view=view,
                **evaluation.mapping(entry, "development", view)["summary"],
            )
            save(path, results)
            print(key, results[key]["global_mrr"], flush=True)
    groups = defaultdict(list)
    for name, value in results.items():
        i = value["identity"]
        group = (
            i["source"],
            i["target"],
            i["n"],
            i["kind"],
            i.get("reflections"),
            i.get("objective"),
            value["view"],
        )
        groups[group].append(name)
    lock = dict(
        directions={},
        metric="Mean development global MRR across fixed seeds 0/1/2; no best-seed selection",
        input_hash=evaluation.data.input_hash,
    )
    for source in range(3):
        for target in range(3):
            if source == target:
                continue
            eligible = []
            for group, names in groups.items():
                if group[:2] != (source, target) or {
                    results[n]["identity"]["seed"] for n in names
                } != {0, 1, 2}:
                    continue
                eligible.append(
                    dict(
                        group=list(group),
                        cells=sorted(
                            names, key=lambda k: results[k]["identity"]["seed"]
                        ),
                        mean_development_mrr=float(
                            np.mean([results[n]["global_mrr"] for n in names])
                        ),
                    )
                )
            unconditioned = [
                e
                for e in eligible
                if e["group"][3] in {"orthogonal", "scaled", "ridge"}
                and e["group"][-1] == "native"
            ]
            conditioned = [
                e
                for e in eligible
                if (
                    e["group"][3]
                    not in {
                        "orthogonal",
                        "scaled",
                        "ridge",
                        "shuffled",
                        "random",
                        "identity",
                    }
                )
                or (
                    e["group"][3] in {"orthogonal", "scaled", "ridge"}
                    and e["group"][-1] == "conditioned"
                )
            ]
            if not unconditioned or not conditioned:
                raise ValueError("Complete three-seed comparisons required")
            key = lambda e: (-e["mean_development_mrr"], str(e["group"]))
            lock["directions"][f"{source}-{target}"] = dict(
                baseline=min(unconditioned, key=key),
                selected=min(conditioned, key=key),
                complete_groups=eligible,
            )
    lock["maps"] = {
        name: dict(path=e["path"], sha256=e["sha256"], identity=e["identity"])
        for name, e in registry.items()
        if any(
            name == results[cell]["map"]
            for d in lock["directions"].values()
            for choice in ("baseline", "selected")
            for cell in d[choice]["cells"]
        )
    }
    save(root / "alignment-selection.json", lock)
    save("docs/semantic-perception/cycle-7-alignment-selection.json", lock)


def final(root):
    evaluation = Evaluation(root, True)
    root = evaluation.root
    lock = json.loads((root / "alignment-selection.json").read_text())
    results = json.loads((root / "map-development-metrics.json").read_text())
    rows = [r for r in evaluation.rows if r["split"] == "final"]
    natives = {m: evaluation.native(m, "final") for m in range(3)}
    width_lock = json.loads((root / "width-selection.json").read_text())
    final_ids = [i for i, r in enumerate(evaluation.rows) if r["split"] == "final"]
    supervised_native = {}
    for model in range(3):
        control = width_lock["models"][str(model)]["matched_native"]
        values = []
        for readout in control["readouts"]:
            if sha(readout["path"]) != readout["sha256"]:
                raise ValueError("Matched native control changed")
            basis = np.load(readout["path"])["linear"]
            q = evaluation.vectors[model][final_ids] @ basis
            p = evaluation.vectors[model][evaluation.n :]
            if not control["kind"].startswith("native-classifier"):
                p = p @ basis
            values.append(
                score(
                    q,
                    p,
                    rows,
                    evaluation.data.inventory,
                    evaluation.complete[model][final_ids],
                    evaluation.complete[model][evaluation.n :],
                )
            )
        supervised_native[model] = values
    report = dict(
        native={str(m): v["summary"] for m, v in natives.items()},
        directions={},
        matched_supervised_native={
            str(m): dict(
                kind=width_lock["models"][str(m)]["matched_native"]["kind"],
                seeds=[v["summary"] for v in values],
            )
            for m, values in supervised_native.items()
        },
        scope="Fresh FEWS; fixed-seed mean performance, individual seed metrics retained; source-only query encoding",
        coverage=json.loads((root / "corpus-summary.json").read_text())["coverage"][
            "final"
        ],
    )
    primary = json.loads((root / "primary-selection.json").read_text())
    scales = [primary["normalization"][f"native-{m}"]["scale"] for m in range(3)]
    # Unit-normalized concatenation is a positive affine rescaling of the
    # existing training-standardized fusion scores, so global ranks agree.
    # Training means subtract a candidate-independent constant and do not rank.
    fusion = score(
        np.concatenate(
            [unit(evaluation.vectors[m][final_ids]) / scales[m] for m in range(3)],
            axis=1,
        ),
        np.concatenate(
            [unit(evaluation.vectors[m][evaluation.n :]) for m in range(3)], axis=1
        ),
        rows,
        evaluation.data.inventory,
        np.logical_and.reduce([evaluation.complete[m][final_ids] for m in range(3)]),
        np.logical_and.reduce(
            [evaluation.complete[m][evaluation.n :] for m in range(3)]
        ),
    )
    report["native_global_fusion"] = dict(
        **fusion["summary"],
        query_encoder_calls=3,
        scope="Global ranking from the same training-standardized three-native fusion used in lexical evaluation; no transfer or encoder-cost-saving claim",
    )
    native_conditioning = json.loads(
        (root / "native-conditioning-selection.json").read_text()
    )
    training = TrainingData(".semantic/cycle-5")
    for model in range(3):
        name = native_conditioning[str(model)]["selected"]
        spec = spectrum(root, model, 5000, 0)
        normalized = name.startswith("input-l2")
        if normalized:
            spec = Spectrum.fit(
                unit(
                    Cache(training, model, MODES[model]).get(
                        training.order(0)[:5000].tolist()
                    )
                )
            )
        if name == "raw":
            value = natives[model]
        elif name == "centered":
            value = evaluation.native(model, "final", mean=spec.mean)
        elif name == "shrinkage-whitening":
            value = evaluation.native(
                model, "final", spec.operator(1, 1e-4, shrinkage=0.1), spec.mean
            )
        else:
            alpha = (
                float(name.rsplit("-", 1)[-1])
                if normalized
                else float(name.split("-")[1])
            )
            epsilon = 1e-4 if normalized else float(name.split("-", 2)[2])
            value = evaluation.native(
                model,
                "final",
                spec.operator(alpha, epsilon),
                spec.mean,
                normalize_first=normalized,
            )
        report.setdefault("native_conditioning", {})[str(model)] = dict(
            selected=name,
            metrics=value["summary"],
            mrr_comparison=paired(value["rr"], natives[model]["rr"], rows, family=3),
            macro_comparison=paired(
                value["correct"],
                natives[model]["correct"],
                rows,
                metric="macro",
                family=3,
            ),
            calibration_scope="No grounding claim from this cosine-only conditioning diagnostic",
        )
    for direction, selection in lock["directions"].items():
        scores = {}
        sense_scores = {}
        entry = {}
        for choice in ("baseline", "selected"):
            scores[choice] = []
            sense_scores[choice] = []
            entry[choice] = []
            for key in selection[choice]["cells"]:
                cell = results[key]
                mapping = lock["maps"][cell["map"]]
                value = evaluation.mapping(mapping, "final", cell["view"])
                scores[choice].append(value["rr"])
                sense_scores[choice].append(value["correct"])
                entry[choice].append(dict(cell=key, **value["summary"]))
        source, target = map(int, direction.split("-"))
        candidate = np.nanmean(np.array(scores["selected"]), axis=0)
        baseline = np.nanmean(np.array(scores["baseline"]), axis=0)
        gain = paired(candidate, baseline, rows, family=6)
        native = paired(candidate, natives[target]["rr"], rows, family=6)
        native_sense = np.nanmean(
            [v["correct"] for v in supervised_native[target]], axis=0
        )
        sense_gain = paired(
            np.nanmean(sense_scores["selected"], axis=0),
            native_sense,
            rows,
            metric="macro",
            family=6,
        )

        def passes(value, margin):
            return bool(value.get("groups")) and all(
                g["adequate"] and g["adjusted"] and g["adjusted"][0] >= margin
                for g in value["groups"].values()
            )

        entry.update(
            gain_comparison=gain,
            native_comparison=native,
            gain_gate=(
                "PASS" if gain["estimate"] >= 0.03 and passes(gain, 1e-15) else "FAIL"
            ),
            native_noninferiority_gate="PASS" if passes(native, -0.05) else "FAIL",
            sense_comparison=sense_gain,
            sense_gain_gate=(
                "PASS"
                if sense_gain.get("estimate") is not None
                and sense_gain["estimate"] >= 0.05
                and passes(sense_gain, 1e-15)
                else "FAIL"
            ),
            sense_family_note="Six direction comparisons, more conservative than the three-native-comparison adjustment in the protocol",
        )
        report["directions"][direction] = entry
        save(root / "alignment-results.json", report)
    for m, value in list(natives.items()) + [("fusion", fusion)]:
        interval = ratio_interval(
            (value["rank"] <= 20) & value["known"], value["known"], rows, family=4
        )
        record = (
            report["native_global_fusion"]
            if m == "fusion"
            else report["native"][str(m)]
        )
        record["r20_interval"] = interval
        record["r20_gate"] = (
            "PASS"
            if interval["conservative_envelope"]
            and interval["conservative_envelope"][0] >= 0.95
            else "FAIL"
        )
    save(root / "alignment-results.json", report)
    save("docs/semantic-perception/cycle-7-alignment-results.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["grid", "selection", "final"])
    p.add_argument("--root", default=".semantic/cycle-7")
    a = p.parse_args()
    dict(grid=grid, selection=select, final=final)[a.stage](a.root)
