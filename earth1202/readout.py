import json
from importlib.resources import files
from pathlib import Path

import numpy as np
from scipy.special import expit

from ._modules import module
from .settings import DATASETS


def candidate_features(times, valid, probability, anchor):
    live = valid & np.isfinite(times) & np.isfinite(probability)
    rows = np.arange(len(times))[:, None]
    phase = np.arange(2)[None, :]
    distance = np.where(
        live & np.isfinite(anchor[:, :, None]),
        np.abs(times - anchor[:, :, None]),
        np.inf,
    )
    nearest = distance.argmin(2)
    anchor_probability = np.where(
        distance[rows, phase, nearest] <= 1e-5,
        probability[rows, phase, nearest],
        np.nan,
    )
    candidate_times = np.concatenate((times, anchor[:, :, None]), axis=2)
    candidate_scores = np.concatenate(
        (probability, anchor_probability[:, :, None]), axis=2
    )
    allowed = np.concatenate((live, np.isfinite(anchor)[:, :, None]), axis=2)
    score = np.where(live, probability, -np.inf)
    best_score = np.where(live.any(2), score.max(2), np.nan)
    best_time = np.where(live.any(2), times[rows, phase, score.argmax(2)], np.nan)
    order = np.argsort(
        -np.where(allowed & np.isfinite(candidate_scores), candidate_scores, -np.inf),
        axis=2,
        kind="stable",
    )
    rank = np.argsort(order, axis=2)
    anchor_offset = candidate_times - anchor[:, :, None]
    inputs = (
        candidate_scores,
        candidate_scores - best_score[:, :, None],
        rank,
        np.arange(candidate_times.shape[-1])[None, None, :],
        phase[:, :, None],
        candidate_times,
        anchor_offset,
        np.abs(anchor_offset),
        candidate_times - anchor[:, ::-1, None],
        candidate_times - best_time[:, :, None],
        candidate_times - best_time[:, ::-1, None],
        best_score[:, :, None],
        best_score[:, ::-1, None],
        live.sum(2)[:, :, None],
        np.isfinite(anchor)[:, :, None],
        np.isfinite(anchor[:, ::-1, None]),
    )
    features = np.empty((*candidate_times.shape, len(inputs)), dtype=np.float32)
    for column, values in enumerate(inputs):
        features[..., column] = values
    return features, allowed


class CalibratedReadout:
    def __init__(self, dataset, parameters=None):
        if dataset not in DATASETS:
            raise ValueError(dataset)
        directory = (
            files("earth1202").joinpath("parameters")
            if parameters is None
            else Path(parameters)
        )
        self.policy = json.loads(
            directory.joinpath(dataset + ".json").read_text(encoding="utf-8")
        )
        with directory.joinpath(dataset + ".npz").open("rb") as stream:
            self.forest = module("frozen_forest").FrozenForest(stream)

    def predict(self, times, valid, probability, anchor, batch_size=4096):
        times, probability, anchor = map(np.asarray, (times, probability, anchor))
        valid = np.asarray(valid, dtype=bool)
        if times.ndim != 3 or times.shape[1:] != (2, 19):
            raise ValueError("Expected 19 candidate slots for each P and S phase")
        if valid.shape != times.shape or probability.shape != times.shape:
            raise ValueError(
                "Candidate scores, times and masks must share the same shape"
            )
        if anchor.shape != times.shape[:2] or batch_size < 1:
            raise ValueError(
                "Expected one P/S anchor pair per record and a positive batch size"
            )
        if self.policy.get("policy") == "original_frozen_anchor":
            return anchor.copy()
        predicted = np.empty(anchor.shape, dtype=np.float64)
        for start in range(0, len(times), batch_size):
            block = slice(start, start + batch_size)
            features, allowed = candidate_features(
                times[block],
                valid[block],
                probability[block],
                anchor[block],
            )
            scores = np.full(allowed.shape, np.nan)
            scores[allowed] = expit(self.forest.raw_decision(features[allowed]))
            predicted[block] = self._decode(times[block], scores, anchor[block])
        return predicted

    def _decode(self, times, scores, anchor):
        prediction = anchor.astype(np.float64, copy=True)
        quality = np.where(np.isfinite(anchor), scores[:, :, -1], -1.0)
        for phase, name in enumerate(("P", "S")):
            config = self.policy[name]
            mode = config["policy"]
            candidates = times[:, phase]
            original = anchor[:, phase]
            limit = config["minimum_score"]
            if mode in ("frozen_anchor", "frozen_anchor_abstention"):
                if limit is not None:
                    prediction[:, phase] = np.where(
                        quality[:, phase] >= limit, original, np.nan
                    )
                continue
            candidate_scores = scores[:, phase, :-1]
            allowed = np.isfinite(candidate_scores)
            radius = config["radius_s"]
            if radius is not None:
                allowed &= (
                    np.abs(candidates - original[:, None]) <= radius
                ) | ~np.isfinite(original[:, None])
            masked = np.where(allowed, candidate_scores, -np.inf)
            best = masked.argmax(1)
            rows = np.arange(len(best))
            best_score = masked[rows, best]
            replace = np.isfinite(best_score)
            if mode == "conditioned_candidate":
                replace &= ~np.isfinite(original) | (
                    best_score - quality[:, phase] > config["margin"]
                )
            elif mode != "highest_candidate_score":
                raise ValueError("Unknown candidate selection policy")
            confidence = np.where(replace, best_score, quality[:, phase])
            picks = np.where(replace, candidates[rows, best], original)
            prediction[:, phase] = (
                picks if limit is None else np.where(confidence >= limit, picks, np.nan)
            )
            quality[:, phase] = confidence
        conflict = np.isfinite(prediction).all(1) & (
            prediction[:, 0] >= prediction[:, 1]
        )
        if self.policy["conflict_resolution"] == "revert_to_original":
            prediction[conflict] = anchor[conflict]
        else:
            prediction[conflict & (quality[:, 0] < quality[:, 1]), 0] = np.nan
            prediction[conflict & (quality[:, 0] >= quality[:, 1]), 1] = np.nan
        return prediction
