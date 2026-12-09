import json
from importlib.resources import files
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch

from . import receiver_math as receiver
from .settings import DATASETS


class ReceiverGuard:
    def __init__(self, dataset, device="cpu", *, parameters=None):
        if dataset not in DATASETS:
            raise ValueError(dataset)
        self.dataset = dataset
        self.device = torch.device(device)
        self.parameters = (
            files("earth1202").joinpath("parameters")
            if parameters is None
            else Path(parameters)
        )
        config = json.loads(
            self.parameters.joinpath("receiver.json").read_text(encoding="utf-8")
        )
        self.config = config["datasets"][dataset]
        self.models = config["models"]
        self.detector = None
        self.rankers = {}
        self.wave_models = {}

    def _load(self, model, name):
        with self.parameters.joinpath(name).open("rb") as stream:
            with np.load(stream, allow_pickle=False) as weights:
                state = {key: torch.from_numpy(weights[key]) for key in weights.files}
        model.load_state_dict(state, strict=True)
        return model.eval().requires_grad_(False).to(self.device)

    def _rank(self, fields, base, selection, index):
        config = self.models[index]
        if index not in self.rankers:
            self.rankers[index] = self._load(
                receiver.Ranker(config["rank_width"]), config["rank"]
            )
        features = receiver.features(fields, "joint", selection)
        time, _, matrix, _, found = receiver.proposals(
            self.rankers[index],
            features,
            fields["support"][selection],
            fields["times"][selection],
            base[selection, 1],
            self.device,
        )
        action = receiver.use_action(matrix, config["gate"], found)
        risk = config["risk"]
        normalized = np.clip(
            (matrix[:, :13] - np.asarray(risk["mean"])) / np.asarray(risk["scale"]),
            -8.0,
            8.0,
        )
        logits = np.column_stack((np.ones(len(normalized)), normalized)) @ np.asarray(
            risk["coefficient"]
        )
        penalty = expit(logits) @ np.array([0.20, 0.30, 0.50])
        adjusted = np.where(found, action - 0.60 * penalty, -np.inf)
        keep = receiver.take(
            np.where(adjusted > 0.0, adjusted, -np.inf),
            self.config["thresholds"][index],
        )
        return time, keep

    @torch.inference_mode()
    def apply(
        self,
        rows,
        waves,
        valid_masks,
        payload,
        *,
        positions=None,
        groups=None,
        eligible=None,
        observation_rows=None,
    ):
        base = np.asarray(payload["predicted_time"])
        if not receiver.needs_review(rows, base):
            return base.copy()
        if positions is None:
            positions = [row.get("position", i) for i, row in enumerate(rows)]
        if groups is None:
            groups = [
                row.get("group", row.get("event_id") or row["trace_id"]) for row in rows
            ]
        packet, observed, eligible = receiver.canonical_arrays(
            rows, payload, positions, groups, eligible
        )
        available = eligible & np.isfinite(base).all(1) & (base[:, 0] < base[:, 1])
        if not available.any():
            return base.copy()
        source = receiver.WaveRows(packet, waves, valid_masks, observed)
        if observation_rows is not None:
            observed = [
                {key: row.get(key) for key in receiver.OBS} for row in observation_rows
            ]
            np.testing.assert_array_equal(
                [row["trace_id"] for row in observed],
                packet["trace_id"],
            )
            np.testing.assert_array_equal(
                [receiver.finite_value(row.get("trace_start_epoch_s")) for row in rows],
                [receiver.finite_value(row["trace_start_epoch_s"]) for row in observed],
            )
        if self.detector is None:
            from seisbench.models import EQTransformer

            self.detector = self._load(
                EQTransformer(original_compatible=False), self.config["detector"]
            )
        model_index = receiver.model_index(self.dataset, packet["group"])
        local = receiver.feature_shapes(
            packet, self.dataset, source, available, self.detector, self.device
        )
        fields, _ = receiver.receiver_fields(packet, observed, local, model_index)
        picks = base.copy()
        for index in range(len(self.models)):
            selection = (model_index == index) & fields["query"]
            if selection.any():
                time, keep = self._rank(fields, base, selection, index)
                picks[selection, 0] = np.where(keep, time, base[selection, 0])
        large = np.abs(picks[:, 0] - base[:, 0]) > receiver.THRESHOLD
        if large.any():
            peers = receiver.donors(packet, observed, local, model_index)
            for i in np.flatnonzero(large):
                if i not in peers:
                    picks[i, 0] = base[i, 0]
                    continue
                index = int(model_index[i])
                config = self.models[index]
                if index not in self.wave_models:
                    self.wave_models[index] = self._load(
                        receiver.ClockNet(config["wave_width"], True),
                        config["wave"],
                    )
                count = receiver.compare_peer(picks[i, 0], base[i], peers[i])[0]
                waveform = receiver.compare_local(
                    packet,
                    local,
                    i,
                    picks[i, 0],
                    source,
                    [self.wave_models[index]],
                    self.device,
                )[0]
                if count < receiver.NEIGHBOR_COUNT and not waveform:
                    picks[i, 0] = base[i, 0]
        return picks
