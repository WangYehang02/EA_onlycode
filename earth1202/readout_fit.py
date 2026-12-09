import argparse
import json
from pathlib import Path

import numpy as np

from .readout import candidate_features
from .settings import DATASETS
from .training import export_forest

TOP = 8
RADII = (0.15, 0.3, 0.7, 1.5, 3.0, 6.0, 15.0, None)
MARGINS = (-0.05, 0.0, 0.03, 0.08, 0.15)


def hits(x, phase, p, tol):
    f = x["fs"]
    y = x["sample"][:, phase]
    expand = (slice(None),) + (None,) * (p.ndim - 1)
    return np.isfinite(p) & (np.abs(p * f[expand] - y[expand]) / f[expand] <= tol)


def evaluate(x, p, tol, select=None):
    if select is None:
        select = np.ones(len(p), bool)
    data = {}
    for j, key in enumerate(("P", "S")):
        pos = x["positive"][:, j] & select
        known = (pos | x["negative"][:, j]) & select
        hit = hits(x, j, p[:, j], tol) & pos
        used = np.isfinite(p[:, j]) & select
        tp = int(hit.sum())
        fp = int((used & known & ~hit).sum())
        fn = int((pos & ~hit).sum())
        data[key] = dict(
            TP=tp,
            FP=fp,
            FN=fn,
            marked=int(pos.sum()),
            issued=int(used.sum()),
            F1=2 * tp / max(2 * tp + fp + fn, 1),
        )
    return data


def optimum(x, phase, p, quality):
    known = (x["positive"][:, phase] | x["negative"][:, phase]) & np.isfinite(p)
    if not known.any():
        return None, 0.0
    idx = np.flatnonzero(known)
    idx = idx[np.argsort(-quality[idx], kind="stable")]
    q = quality[idx]
    last = np.r_[q[1:] != q[:-1], True]
    tp = np.cumsum(hits(x, phase, p, 0.1)[idx])
    n = int(x["positive"][:, phase].sum())
    f = np.where(last, 2 * tp / (n + np.arange(1, len(q) + 1)), -np.inf)
    k = int(f.argmax())
    return float(q[k]), float(f[k])


def options(x, phase):
    old = x["anchor"][:, phase]
    times = x["times"][:, phase]
    valid = (
        x["valid"][:, phase]
        & np.isfinite(times)
        & np.isfinite(x["probability"][:, phase])
    )
    prob = x["probability"][:, phase]
    dist = np.where(
        valid & np.isfinite(old[:, None]), np.abs(times - old[:, None]), np.inf
    )
    nearest = dist.argmin(1)
    idx = np.arange(len(old))
    old_q = np.where(dist[idx, nearest] <= 1e-5, prob[idx, nearest], 1.0)
    if "calibrated_anchor_score" in x:
        old_q = x["calibrated_anchor_score"][:, phase]
    old_q = np.where(np.isfinite(old), old_q, -1.0)
    baseline = (
        dict(policy="frozen_anchor", radius_s=None, margin=None, minimum_score=None),
        old,
        old_q,
    )
    yield baseline
    threshold, _ = optimum(x, phase, old, old_q)
    if threshold is not None:
        yield (
            dict(
                policy="frozen_anchor_abstention",
                radius_s=None,
                margin=None,
                minimum_score=threshold,
            ),
            np.where(old_q >= threshold, old, np.nan),
            old_q,
        )
    for radius in RADII:
        allowed = (
            valid
            if radius is None
            else valid & ((dist <= radius) | ~np.isfinite(old[:, None]))
        )
        s = np.where(allowed, prob, -np.inf)
        max_at = s.argmax(1)
        high_q = s[idx, max_at]
        top = times[idx, max_at]
        for margin in MARGINS:
            use = np.isfinite(high_q) & (
                ~np.isfinite(old) | ((high_q - old_q) > margin)
            )
            candidate = np.where(use, top, old)
            q = np.where(use, high_q, old_q)
            for threshold in (None, optimum(x, phase, candidate, q)[0]):
                if threshold is None:
                    proposed = candidate
                else:
                    proposed = np.where(q >= threshold, candidate, np.nan)
                yield (
                    dict(
                        policy="conditioned_candidate",
                        radius_s=radius,
                        margin=margin,
                        minimum_score=threshold,
                    ),
                    proposed,
                    q,
                )
    top_q = np.where(valid, prob, -np.inf)
    best = top_q.argmax(1)
    q = top_q[idx, best]
    pick = np.where(np.isfinite(q), times[idx, best], old)
    q = np.where(np.isfinite(q), q, old_q)
    for threshold in (None, optimum(x, phase, pick, q)[0]):
        which = pick if threshold is None else np.where(q >= threshold, pick, np.nan)
        yield dict(
            policy="highest_candidate_score",
            radius_s=None,
            margin=None,
            minimum_score=threshold,
        ), which, q


def single_f1(x, phase, p):
    pos = x["positive"][:, phase]
    issued = np.isfinite(p) & (pos | x["negative"][:, phase])
    correct = hits(x, phase, p, 0.1) & pos
    return 2 * int(correct.sum()) / max(int(issued.sum()) + int(pos.sum()), 1)


def select(x):
    ranked = []
    for phase in (0, 1):
        ranked_one = []
        signatures = set()
        for cfg, p, q in options(x, phase):
            sig = np.nan_to_num(p, nan=-2.0).tobytes()
            if sig in signatures:
                continue
            signatures.add(sig)
            changes = int(
                (
                    ~np.isclose(
                        x["anchor"][:, phase], p, atol=1e-9, rtol=0.0, equal_nan=True
                    )
                ).sum()
            )
            ranked_one.append(((single_f1(x, phase, p), -changes), cfg, p, q))
            if len(ranked_one) >= 2 * TOP:
                ranked_one = sorted(ranked_one, key=lambda item: item[0], reverse=True)[
                    :TOP
                ]
        ranked.append(sorted(ranked_one, key=lambda item: item[0], reverse=True)[:TOP])
    best = None
    anchor = x["anchor"]
    for _, p_cfg, p, pq in ranked[0]:
        for _, s_cfg, s, sq in ranked[1]:
            trial = np.stack((p, s), 1)
            conflicts = np.isfinite(trial).all(1) & (trial[:, 0] >= trial[:, 1])
            for resolution in ("revert_to_original", "drop_lower_score"):
                pred = trial.copy()
                if resolution == "revert_to_original":
                    pred[conflicts] = anchor[conflicts]
                else:
                    pred[conflicts & (pq < sq), 0] = np.nan
                    pred[conflicts & (pq >= sq), 1] = np.nan
                totals = evaluate(x, pred, 0.1)
                score = (totals["P"]["F1"] + totals["S"]["F1"]) / 2
                move = int(
                    (
                        ~np.isclose(pred, anchor, atol=1e-9, rtol=0.0, equal_nan=True)
                    ).sum()
                )
                key = (score, -move)
                if best is None or key > best[0]:
                    best = (key, p_cfg, s_cfg, resolution, pred)
    old_metric = evaluate(x, anchor, 0.1)
    old_score = (old_metric["P"]["F1"] + old_metric["S"]["F1"]) / 2
    if old_score >= best[0][0]:
        return anchor, dict(policy="original_frozen_anchor")
    return best[4], dict(P=best[1], S=best[2], conflict_resolution=best[3])


def fit_readout(dataset, observations, output):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits

    if dataset not in DATASETS:
        raise ValueError(dataset)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    forest_path = output / (dataset + ".npz")
    policy_path = output / (dataset + ".json")
    if forest_path.exists() or policy_path.exists():
        raise FileExistsError(forest_path)

    feature, allowed = candidate_features(
        observations["times"],
        observations["valid"],
        observations["probability"],
        observations["anchor"],
    )
    anchor = observations["anchor"]
    sample = observations["sample"]
    positive, negative = observations["positive"], observations["negative"]
    rate = observations["fs"][:, None, None]
    marked = np.isfinite(sample) & positive
    known = marked | negative
    times = np.concatenate((observations["times"], anchor[:, :, None]), axis=2)
    target = marked[:, :, None] & (
        np.abs(times * rate - sample[:, :, None]) / rate <= 0.1
    )
    use = known[:, :, None] & allowed
    if not use.any():
        raise ValueError("No supervised candidate slots")
    weight = np.broadcast_to(
        1 / np.maximum(allowed.sum(2, keepdims=True), 1), times.shape
    )[use].copy()
    target = target[use]
    scale = min(
        6.0, max(1.0, float(weight[~target].sum() / max(weight[target].sum(), 1.0)))
    )
    weight[target] *= scale
    weight /= weight.mean()
    model = HistGradientBoostingClassifier(
        max_iter=140,
        max_leaf_nodes=35,
        learning_rate=0.07,
        l2_regularization=1.0,
        min_samples_leaf=30,
        early_stopping=False,
        random_state=1209,
    )
    with threadpool_limits(limits=2):
        model.fit(feature[use], target, sample_weight=weight)
        probability = np.full(times.shape, np.nan)
        indices = np.argwhere(allowed)
        for start in range(0, len(indices), 65536):
            block = tuple(indices[start : start + 65536].T)
            probability[block] = model.predict_proba(feature[block])[:, 1]
    _, policy = select(
        {
            **observations,
            "probability": probability[:, :, :-1],
            "calibrated_anchor_score": probability[:, :, -1],
        }
    )
    export_forest(model, forest_path)
    with policy_path.open("x", encoding="utf-8") as stream:
        json.dump(policy, stream, allow_nan=False, indent=2)
        stream.write("\n")
    return policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with (
        np.load(args.candidates, allow_pickle=False) as candidate,
        np.load(args.annotations, allow_pickle=False) as label,
    ):
        np.testing.assert_array_equal(candidate["trace_id"], label["trace_id"])
        data = {
            key: candidate[key] for key in ("times", "valid", "probability", "anchor")
        }
        data.update(
            {key: label[key] for key in ("sample", "positive", "negative", "fs")}
        )
    fit_readout(args.dataset, data, args.output)


if __name__ == "__main__":
    main()
