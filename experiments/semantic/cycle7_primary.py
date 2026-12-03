"""Frozen-feature WSD selection/calibration and sealed final evaluation.

No transformer training: supervised tracks fit shared candidate features on the
same training observations. Missing scores remain execution failures.
"""

import argparse
import json
import re
from collections import Counter

import numpy as np

from perception.contracts import UNKNOWN, digest
from perception.representations import unit

from .cycle3_metrics import binary_metrics
from .cycle4_corpus import save
from .cycle4_metrics import balanced_weights
from .cycle5_calibrate import predict, sigmoid, thresholds
from .cycle5_extract import Cache
from .cycle5_metrics import labeled
from .cycle6_corpus import sha
from .cycle7_extract import MODES, Data, PairCache
from .cycle7_metrics import gate, paired, ratio_interval


def fit_logistic(x, y, l2=1.0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid logistic training population")
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-8)
    design = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    w = np.zeros(design.shape[1])
    penalty = np.eye(len(w)) * l2
    penalty[0, 0] = 1e-6
    for _ in range(100):
        p = sigmoid(design @ w)
        gradient = design.T @ (p - y) + penalty @ w
        step = np.linalg.solve((design.T * (p * (1 - p))) @ design + penalty, gradient)
        # Backtracking prevents separated or highly correlated features diverging.
        objective = lambda a: float(
            np.logaddexp(0, design @ a).sum() - y @ (design @ a) + 0.5 * a @ penalty @ a
        )
        old = objective(w)
        rate = 1.0
        while rate > 1e-8 and objective(w - rate * step) > old:
            rate /= 2
        w -= rate * step
        if np.max(abs(rate * step)) < 1e-8:
            break
    return dict(mean=mean.tolist(), scale=scale.tolist(), weights=w.tolist(), l2=l2)


def logits(fit, x):
    return np.column_stack(
        [np.ones(len(x)), (x - np.array(fit["mean"])) / np.array(fit["scale"])]
    ) @ np.array(fit["weights"])


def tokens(text):
    return set(re.findall(r"\w+", text.casefold()))


def build_features(root):
    data = Data(root)
    n = len(data.rows)
    template_lock = json.loads((data.root / "candidate-selection.json").read_text())
    values, valid, identities = {}, {}, {}
    rids = np.array([r for r, p in data.pairs], int)
    pids = np.array([p for r, p in data.pairs], int)
    for model in range(3):
        cache = Cache(data, model, MODES[model])
        complete = np.array([i in cache.completed for i in range(len(data.items))])
        vector = unit(np.asarray(cache.array, dtype=np.float64))
        vector[~complete] = 0
        score = np.einsum("ij,ij->i", vector[rids], vector[n + pids])
        okay = complete[rids] & complete[n + pids]
        values[f"native-{model}"] = score
        valid[f"native-{model}"] = okay
        identities[f"native-{model}"] = dict(
            space_id=cache.identity["space_id"],
            completed=len(cache.completed),
            expected=len(data.items),
            failed=int((~complete).sum()),
        )
        # Global top-20 retrieval is cached without opening labels.
        top_path = data.root / f"global-top20-{model}.npz"
        if not top_path.exists():
            top = np.full((n, 20), -1, np.int32)
            top_scores = np.full((n, 20), -np.inf)
            order = np.argsort([p["id"] for p in data.inventory])
            proto = vector[n:][order]
            for start in range(0, n, 128):
                scores = vector[start : start + 128] @ proto.T
                scores[:, ~complete[n:][order]] = -np.inf
                # Stable sorting implements concept-ID tie break, including rare ties.
                ix = np.argsort(-scores, axis=1, kind="stable")[:, :20]
                for j, k in enumerate(range(start, min(start + 128, n))):
                    if complete[k]:
                        good = np.isfinite(scores[j, ix[j]])
                        top[k, : good.sum()] = order[ix[j][good]]
                        top_scores[k, : good.sum()] = scores[j, ix[j][good]]
            np.savez(
                top_path,
                top=top,
                scores=top_scores,
                input_hash=np.array(data.input_hash),
                space_id=np.array(cache.identity["space_id"]),
            )
        del vector
    definitions = [tokens(p["definition"]) for p in data.inventory]
    contexts = [tokens(r["text"]) - tokens(r["surface"]) for r in data.rows]
    values["lexical"] = np.array(
        [
            len(contexts[r] & definitions[p]) / max(1, len(definitions[p]))
            for r, p in data.pairs
        ]
    )
    frequency = Counter(
        s for r in data.rows if r["split"] == "train" for s in r.get("senses", [])
    )
    values["frequency"] = np.log1p(
        [frequency[data.inventory[p]["id"]] for r, p in data.pairs]
    )
    valid.update({k: np.ones(len(data.pairs), bool) for k in ("lexical", "frequency")})
    for model in (0, 1):
        template = template_lock["models"][str(model)]["template"]
        cache = PairCache(data, model, template)
        complete = np.array([i in cache.completed for i in range(len(data.pairs))])
        values[f"candidate-{model}"] = np.asarray(cache.values[:, 0]).copy()
        valid[f"candidate-{model}"] = np.asarray(cache.valid).copy() & complete
        # Retain NLI support as calibration covariates, never as truth values.
        values[f"contradiction-{model}"] = np.asarray(cache.values[:, 1]).copy()
        values[f"neutral-{model}"] = np.asarray(cache.values[:, 2]).copy()
        identities[f"candidate-{model}"] = cache.identity
    np.savez(
        data.root / "features.npz",
        **values,
        **{"valid-" + k: v for k, v in valid.items()},
    )
    save(
        data.root / "features.json",
        dict(
            input_hash=data.input_hash,
            identities=identities,
            schema="cycle7-shared-candidate-v1",
            feature_archive_sha256=sha(data.root / "features.npz"),
            values_hash=digest({k: digest(v.tolist()) for k, v in values.items()}),
        ),
    )
    print(
        json.dumps({"feature_pairs": len(data.pairs), "identities": identities}),
        flush=True,
    )


class Scores:
    def __init__(self, root, final=False):
        self.data = Data(root, final)
        self.root = self.data.root
        meta = json.loads((self.root / "features.json").read_text())
        if meta["input_hash"] != self.data.input_hash:
            raise ValueError("Feature input identity mismatch")
        if sha(self.root / "features.npz") != meta["feature_archive_sha256"]:
            raise ValueError("Candidate feature archive changed")
        archive = np.load(self.root / "features.npz")
        self.values = {
            k: archive[k] for k in archive.files if not k.startswith("valid-")
        }
        self.valid = {
            k[6:]: archive[k] for k in archive.files if k.startswith("valid-")
        }
        self.rows = labeled(self.data.rows, self.data.inventory)
        self.ids = {
            s: [i for i, r in enumerate(self.rows) if r["split"] == s]
            for s in ("train", "calibration", "development", "final")
        }
        self.pair_rows = np.array([r for r, _ in self.data.pairs])
        self.train_pairs = np.array(
            [self.rows[r]["split"] == "train" for r, _ in self.data.pairs]
        )
        self.count = np.log1p([len(self.data.pair_rows[r]) for r, _ in self.data.pairs])
        self.classifiers = {}
        self.normalization = {}

    def augment(self, lock=None):
        names = [f"native-{i}" for i in range(3)]
        for name in names:
            mean = float(self.values[name][self.train_pairs].mean())
            scale = max(float(self.values[name][self.train_pairs].std()), 1e-8)
            self.normalization[name] = dict(mean=mean, scale=scale)
        self.values["native-fusion"] = (
            sum(
                (self.values[n] - self.normalization[n]["mean"])
                / self.normalization[n]["scale"]
                for n in names
            )
            / 3
        )
        self.valid["native-fusion"] = np.logical_and.reduce(
            [self.valid[n] for n in names]
        )
        x = np.column_stack(
            [self.values[n] for n in names + ["lexical", "frequency"]] + [self.count]
        )
        y = np.array(
            [
                self.data.inventory[p]["id"] in self.rows[r]["targets"]
                for r, p in self.data.pairs
            ],
            float,
        )
        # Identical retained training observation labels and negative candidate pools.
        for name, design in [("linear-baseline", x)] + [
            (
                f"linear-candidate-{i}",
                np.column_stack(
                    [
                        x,
                        self.values[f"candidate-{i}"],
                        self.values[f"contradiction-{i}"],
                        self.values[f"neutral-{i}"],
                    ]
                ),
            )
            for i in range(2)
        ]:
            fit = (
                lock["classifiers"][name]
                if lock
                else fit_logistic(design[self.train_pairs], y[self.train_pairs])
            )
            self.classifiers[name] = fit
            self.values[name] = logits(fit, design)
            self.valid[name] = self.valid["native-fusion"].copy()
            if name.startswith("linear-candidate-"):
                self.valid[name] &= self.valid["candidate-" + name.rsplit("-", 1)[1]]
        if lock and self.normalization != lock["normalization"]:
            raise ValueError("Training-only normalization differs from lock")
        if lock:
            self.add_margin_control(lock["zero_shot_baseline"])

    def add_margin_control(self, source):
        self.values["relative-margin"] = self.values[source]
        self.valid["relative-margin"] = self.valid[source]

    def rank(self, name, ids):
        out = {
            k: []
            for k in (
                "correct",
                "mrr",
                "rank",
                "best",
                "available",
                "execution_complete",
                "features",
                "raw",
                "candidates",
            )
        }
        for i in ids:
            row = self.rows[i]
            allpairs = self.data.pair_rows[i]
            pairs = [(j, p) for j, p in allpairs if self.valid[name][j]]
            complete = len(pairs) == len(allpairs)
            out["execution_complete"].append(complete)
            if not complete:
                pairs = []
            pairs.sort(
                key=lambda jp: (
                    -self.values[name][jp[0]],
                    self.data.inventory[jp[1]]["id"],
                )
            )
            raw = np.array([self.values[name][j] for j, p in pairs])
            concepts = [self.data.inventory[p]["id"] for j, p in pairs]
            rank = min(
                [n + 1 for n, c in enumerate(concepts) if c in row["targets"]],
                default=float("inf"),
            )
            out["rank"].append(rank if row["targets"] else np.nan)
            out["correct"].append(float(rank == 1) if row["targets"] else np.nan)
            out["mrr"].append(1 / rank if row["targets"] else np.nan)
            out["best"].append(concepts[0] if concepts else UNKNOWN)
            out["available"].append(bool(allpairs))
            out["raw"].append(raw)
            out["candidates"].append(concepts)
            top = raw[0] if len(raw) else 0
            features = [
                top,
                top - raw[1] if len(raw) > 1 else 0,
                float(raw.std()) if len(raw) else 0,
                np.log1p(len(raw)),
                float(raw[:5].mean()) if len(raw) else 0,
                len(pairs) / max(len(allpairs), 1),
            ]
            for model in (0, 1):
                # Calibration may use only the same scorer's extra outputs.
                own = name.endswith("candidate-" + str(model))
                features += [
                    (
                        float(self.values[f"contradiction-{model}"][pairs[0][0]])
                        if pairs and own
                        else 0
                    ),
                    (
                        float(self.values[f"neutral-{model}"][pairs[0][0]])
                        if pairs and own
                        else 0
                    ),
                ]
            if name == "relative-margin":
                # Same candidate ranking as the locked comparator; rejection
                # calibration sees only its top-versus-runner-up score margin.
                features = [features[1]] + [0.0] * 9
            out["features"].append(features)
        for key in (
            "correct",
            "mrr",
            "rank",
            "available",
            "execution_complete",
            "features",
        ):
            out[key] = np.asarray(out[key])
        return out


def summary(rank, rows):
    known = np.array([bool(r["targets"]) for r in rows])
    weights, groups = balanced_weights(rows, known)
    return dict(
        observations=len(rows),
        known=int(known.sum()),
        micro=float(np.nanmean(rank["correct"])),
        macro=float(np.nansum(rank["correct"] * weights)) if weights.any() else None,
        mrr=float(np.nanmean(rank["mrr"])),
        groups=groups,
        source_groups=len({r["document"] for r in rows}),
        execution_failures=int((~rank["execution_complete"]).sum()),
        **{
            f"recall_at_{k}": float(np.mean(rank["rank"][known] <= k))
            for k in (2, 5, 10, 20)
        },
    )


def posterior(rank, rows, fit, temperature):
    unknown = predict(fit, rank["features"])
    probabilities, confidence, nll, brier, winning, correctness = [], [], [], [], [], []
    for i, (raw, candidates, row) in enumerate(
        zip(rank["raw"], rank["candidates"], rows)
    ):
        if len(raw):
            p = np.exp((raw - raw.max()) / temperature)
            p = p / p.sum() * (1 - unknown[i])
        else:
            p = np.array([])
            unknown[i] = 1.0
        p = np.append(p, unknown[i])
        acceptable = (
            [j for j, c in enumerate(candidates) if c in row["targets"]]
            if row["targets"]
            else [len(candidates)]
        )
        complete = rank.get("execution_complete", np.ones(len(rows), bool))[i]
        mass = p[acceptable].sum() if complete else 0.0
        target = np.zeros(len(p))
        if acceptable:
            target[acceptable] = 1 / len(acceptable)
        nll.append(-np.log(max(mass, 1e-12)))
        brier.append(float(((p - target) ** 2).sum()) if complete else 2.0)
        confidence.append(float(p[:-1].max()) if len(raw) else 0.0)
        winning.append(float(p.max()))
        correctness.append(complete and int(np.argmax(p)) in acceptable)
        probabilities.append(p.tolist())
    winning = np.array(winning)
    correctness = np.array(correctness)
    bins = np.minimum((winning * 10).astype(int), 9)
    ece = sum(
        float((bins == b).mean())
        * abs(float(correctness[bins == b].mean()) - float(winning[bins == b].mean()))
        for b in range(10)
        if (bins == b).any()
    )
    return dict(
        unknown=unknown,
        confidence=np.array(confidence),
        probabilities=probabilities,
        metrics=dict(
            set_valued_nll=float(np.mean(nll)),
            brier_uniform_gold=float(np.mean(brier)),
            ece10=ece,
        ),
    )


def selection(root):
    scores = Scores(root)
    scores.augment()
    ids = scores.ids["development"]
    rows = [scores.rows[i] for i in ids]
    names = (
        ["lexical", "frequency"]
        + [f"native-{i}" for i in range(3)]
        + ["native-fusion", "linear-baseline"]
        + [
            f"{prefix}{i}"
            for prefix in ("candidate-", "linear-candidate-")
            for i in range(2)
        ]
    )
    results = {name: summary(scores.rank(name, ids), rows) for name in names}
    # One embedding model or lexical control matches the single cross-encoder arm.
    baseline = max(
        names[:5], key=lambda name: (results[name]["macro"], -names.index(name))
    )
    scores.add_margin_control(baseline)
    names.append("relative-margin")
    results["relative-margin"] = summary(scores.rank("relative-margin", ids), rows)
    selection_lock = dict(
        schema="cycle6-primary-selection-v1",
        input_hash=scores.data.input_hash,
        candidates=json.loads((scores.root / "candidate-selection.json").read_text()),
        development=results,
        zero_shot_baseline=baseline,
        relative_margin_control="Same ranking as the development-selected matched zero-shot baseline; unknown calibration uses only top-minus-runner-up margin, temperature fit on calibration",
        supervised_baseline="linear-baseline",
        classifiers=scores.classifiers,
        normalization=scores.normalization,
        training_observations=len(scores.ids["train"]),
        training_candidate_pairs=int(scores.train_pairs.sum()),
        native_fusion_scope="Three query encoders; separate higher-cost control, not the one-encoder primary comparator",
        supervised_cost="Baseline uses three native encoders; augmented models add one candidate scorer with identical labels",
    )
    cal_ids = scores.ids["calibration"]
    cal_rows = [scores.rows[i] for i in cal_ids]
    calibration = dict(
        schema="cycle6-calibration-v1", input_hash=scores.data.input_hash, models={}
    )
    for name in names:
        rank = scores.rank(name, cal_ids)
        dev_rank = scores.rank(name, ids)
        if (
            not rank["execution_complete"].all()
            or not dev_rank["execution_complete"].all()
        ):
            raise ValueError(
                "Calibration/selection cell blocked by incomplete inference; preserve failure census"
            )
        labels = np.array([not r["targets"] for r in cal_rows], float)
        fitted = []
        for l2 in (0.01, 0.1, 1.0):
            fit = fit_logistic(rank["features"], labels, l2)
            for temperature in (0.25, 0.5, 1.0, 2.0, 4.0):
                p = posterior(rank, cal_rows, fit, temperature)
                fitted.append((p["metrics"]["set_valued_nll"], l2, temperature, fit))
        loss, l2, temperature, fit = min(fitted, key=lambda x: x[:3])
        p = posterior(dev_rank, rows, fit, temperature)
        correct = np.array([c in r["targets"] for c, r in zip(dev_rank["best"], rows)])
        policy = thresholds(
            p["unknown"], p["confidence"], correct, rows, dev_rank["available"]
        )
        calibration["models"][name] = dict(
            fit=fit,
            temperature=temperature,
            calibration_nll=loss,
            calibration_observations=len(cal_ids),
            development_policy=policy,
            calibration_prior_unknown=float(labels.mean()),
            prior_semantics="Fitted empirical unknown prevalence; conditional known candidates uniform before score likelihoods",
            calibration_id="cycle6-calibration:"
            + digest([name, fit, temperature, policy, scores.data.input_hash]),
        )
    save(scores.root / "primary-selection.json", selection_lock)
    save(scores.root / "primary-calibration.json", calibration)
    save("docs/semantic-perception/cycle-7-primary-selection.json", selection_lock)
    save("docs/semantic-perception/cycle-7-primary-calibration.json", calibration)
    print(json.dumps(dict(baseline=baseline, development=results)), flush=True)


def final(root):
    scores = Scores(root, True)
    lock = json.loads((scores.root / "primary-selection.json").read_text())
    calibration = json.loads((scores.root / "primary-calibration.json").read_text())
    scores.augment(lock)
    ids = scores.ids["final"]
    rows = [scores.rows[i] for i in ids]
    known = np.array([bool(r["targets"]) for r in rows])
    available = np.array([bool(r["candidates"]) for r in rows])
    ranks, report = {}, dict(population=len(rows), methods={}, comparisons={})
    family = max(3, len(calibration["models"]))
    report["grounding_multiplicity_family"] = family
    report["grounding_multiplicity_note"] = (
        "Conservative pre-final amendment: adjust across every reported method, exceeding the three-family protocol minimum"
    )
    for name, cal in calibration["models"].items():
        rank = scores.rank(name, ids)
        ranks[name] = rank
        p = posterior(rank, rows, cal["fit"], cal["temperature"])
        policy = cal["development_policy"]
        complete = rank["execution_complete"]
        reject = (p["unknown"] >= policy["unknown_threshold"]) & available & complete
        accept = (
            (p["confidence"] >= policy["known_threshold"])
            & available
            & ~reject
            & complete
        )
        correct = np.array([c in r["targets"] for c, r in zip(rank["best"], rows)])
        unknown_precision = ratio_interval(reject & ~known, reject, rows, family=family)
        unknown_recall = ratio_interval(
            reject & ~known, ~known & available, rows, family=family
        )
        coverage = ratio_interval(accept & known, known, rows, family=family)
        risk = ratio_interval(accept & ~correct, accept, rows, family=family)
        lexical_recall = ratio_interval(
            (rank["rank"] <= 10) & known, known, rows, family=family
        )
        unknown_gate = ratio_gate(unknown_precision, 0.8, True) and ratio_gate(
            unknown_recall, 0.7, True
        )
        known_gate = ratio_gate(coverage, 0.2, True) and ratio_gate(risk, 0.05, False)
        risk_curve = []
        for threshold in np.linspace(0, 1, 101):
            take = (p["confidence"] >= threshold) & available & ~reject & complete
            risk_curve.append(
                dict(
                    threshold=float(threshold),
                    accepted=int(take.sum()),
                    known_coverage=float(take[known].mean()),
                    error=float((~correct[take]).mean()) if take.any() else None,
                )
            )
        groups = {}
        for subgroup, mask in {
            "known": known,
            "aliased_unknown": ~known & available,
            "empty_alias": ~available,
            "multiword": np.array([len(r["expression"].split()) > 1 for r in rows]),
        }.items():
            groups[subgroup] = dict(
                n=int(mask.sum()),
                accepted=int((accept & mask).sum()),
                accepted_errors=int((accept & mask & ~correct).sum()),
                unknown_probability=(
                    float(p["unknown"][mask].mean()) if mask.any() else None
                ),
            )
        report["methods"][name] = dict(
            discrimination=summary(rank, rows),
            lexical_candidate_recall_at_10=lexical_recall,
            lexical_recall_gate=(
                "PASS" if ratio_gate(lexical_recall, 0.95, True) else "FAIL"
            ),
            proper=p["metrics"],
            aliased_unknown_precision=unknown_precision,
            aliased_unknown_recall=unknown_recall,
            known_coverage=coverage,
            selective_error_including_unknown=risk,
            unknown_gate="PASS" if unknown_gate else "FAIL",
            grounding_gate="PASS" if known_gate else "FAIL",
            unknown_ranking=binary_metrics(
                p["unknown"][available & complete], (~known)[available & complete]
            ),
            unknown_ranking_complete_inputs=int((available & complete).sum()),
            failure_policy="Incomplete inputs abstain, receive zero discrimination/rejection credit and clipped NLL/maximal Brier penalties; ranking summaries use complete inputs only",
            risk_coverage=risk_curve,
            subgroups=groups,
            calibration_unknown_prevalence=cal["calibration_prior_unknown"],
            final_unknown_prevalence=float((~known).mean()),
            accepted_unknowns=int((accept & ~known).sum()),
        )
    for prefix, baseline in [
        ("candidate-", lock["zero_shot_baseline"]),
        ("linear-candidate-", "linear-baseline"),
    ]:
        for model in range(2):
            name = prefix + str(model)
            comparison = paired(
                ranks[name]["correct"],
                ranks[baseline]["correct"],
                rows,
                "macro",
                family=4,
            )
            result = gate(comparison)
            if comparison["estimate"] is None or comparison["estimate"] < 0.05:
                result = "FAIL"
            report["comparisons"][name] = dict(
                baseline=baseline, paired_macro=comparison, gate=result
            )
    report["precision"] = {}
    pair_rows = np.array([r for r, _ in scores.data.pairs])
    pair_prototypes = np.array([p for _, p in scores.data.pairs]) + len(scores.rows)
    for model in range(3):
        name = f"native-{model}"
        cache = Cache(scores.data, model, MODES[model])
        vector = unit(np.asarray(cache.array, np.float32))
        fp32 = np.einsum("ij,ij->i", vector[pair_rows], vector[pair_prototypes])
        original = scores.values[name]
        scores.values[name] = fp32
        rank32 = scores.rank(name, ids)
        scores.values[name] = original
        rank64 = ranks[name]
        cal = calibration["models"][name]
        p64 = posterior(rank64, rows, cal["fit"], cal["temperature"])
        p32 = posterior(rank32, rows, cal["fit"], cal["temperature"])
        maximum = 0.0
        for i in range(len(rows)):
            a = dict(zip(rank64["candidates"][i] + [UNKNOWN], p64["probabilities"][i]))
            b = dict(zip(rank32["candidates"][i] + [UNKNOWN], p32["probabilities"][i]))
            maximum = max(maximum, max(abs(a[c] - b[c]) for c in a))
        policy = cal["development_policy"]
        decisions = lambda p, r: [
            (
                "unknown"
                if u >= policy["unknown_threshold"] or not avail
                else best if confidence >= policy["known_threshold"] else "abstain"
            )
            for u, confidence, avail, best in zip(
                p["unknown"], p["confidence"], available, r["best"]
            )
        ]
        agreement = float(np.mean(np.array(rank64["best"]) == np.array(rank32["best"])))
        ranking_agreement = float(
            np.mean(
                [a == b for a, b in zip(rank64["candidates"], rank32["candidates"])]
            )
        )
        decision_agreement = decisions(p64, rank64) == decisions(p32, rank32)
        report["precision"][name] = dict(
            max_posterior_error=maximum,
            best_candidate_agreement=agreement,
            full_lexical_candidate_order_agreement=ranking_agreement,
            calibrated_decision_parity=decision_agreement,
            near_ties_1e_6=int(
                sum(len(r) > 1 and r[0] - r[1] <= 1e-6 for r in rank64["raw"])
            ),
            eligibility=(
                "PASS"
                if maximum <= 1e-6
                and agreement == 1.0
                and ranking_agreement == 1.0
                and decision_agreement
                else "FAIL"
            ),
            scope="FP32 cosine dot products versus FP64; stored encoder outputs are FP32 in both arms",
        )
    # Text-free row predictions allow exact paired reanalysis without raw quotations.
    output = dict(
        ids=[r["id"] for r in rows],
        document=[r["document"] for r in rows],
        expression_hash=[digest(r["expression"]) for r in rows],
        known=known.tolist(),
        predictions={n: r["best"] for n, r in ranks.items()},
    )
    save(scores.root / "primary-predictions.json", output)
    save(scores.root / "primary-results.json", report)
    save("docs/semantic-perception/cycle-7-primary-metrics.json", report)
    print(
        json.dumps(
            {
                n: dict(
                    macro=r["discrimination"]["macro"],
                    unknown=r["unknown_gate"],
                    grounding=r["grounding_gate"],
                )
                for n, r in report["methods"].items()
            }
        ),
        flush=True,
    )


def ratio_gate(value, target, lower):
    if (
        not all(g["adequate"] for g in value.get("groups", {}).values())
        or value.get("conservative_envelope") is None
    ):
        return False
    return (
        value["conservative_envelope"][0] >= target
        if lower
        else value["conservative_envelope"][1] <= target
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["features", "selection", "final"])
    parser.add_argument("--root", default=".semantic/cycle-7")
    args = parser.parse_args()
    {"features": build_features, "selection": selection, "final": final}[args.stage](
        args.root
    )
