"""Pinned native SeisBench architectures, no pretrained weights or launcher.

Import/call this module only inside an admitted science worker. Labels never
enter a model input. This is a fixed-budget training adaptation of the native
architecture, not a claim to reproduce the authors' complete training recipe.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
from pathlib import Path


SEISBENCH_VERSION = "0.12.3"
PINNED_PACKAGE_SOURCES = {
    "seisbench/models/eqcct.py": "5001e152fc570fe134ddbe6e1ae56da2febc69d7715bc932cb3231ea117cb860",
    "seisbench/models/aepicker.py": "cc287acd50b8b28011d38c55b6d85f6525ca6844a54079047d2c39a08919b6f3",
    "seisbench/models/base.py": "2beac278a1707a5b6f37d5dec7cb9024fa1063641e8d53d6e673c3669e50026f",
}
FAMILIES = {
    "M05": {"name": "EQCCT-P", "samples": 6000, "classes": 1,
            "loss": "masked_P_probability_BCE", "P_index": 0},
    "M14": {"name": "BasicPhaseAE", "samples": 600, "classes": 3,
            "loss": "partial_NPS_categorical_CE_unknown_labels_masked", "P_index": 1},
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_installed_sources():
    distribution = importlib.metadata.distribution("seisbench")
    if distribution.version != SEISBENCH_VERSION:
        raise RuntimeError("Pinned SeisBench version mismatch")
    actual = {}
    for relative, expected in PINNED_PACKAGE_SOURCES.items():
        path = Path(distribution.locate_file(relative))
        value = sha256(path)
        if value != expected:
            raise RuntimeError("Pinned SeisBench source differs: " + str(path))
        actual[relative] = {"path": str(path), "sha256": value}
    return {"seisbench_version": distribution.version, "sources": actual}


def build_model(candidate, seed=42):
    if candidate not in FAMILIES:
        raise ValueError("Unregistered family: " + candidate)
    verify_installed_sources()  # must precede native model import
    import torch
    from seisbench.models import EQCCTP, BasicPhaseAE
    torch.manual_seed(seed)
    if candidate == "M05":
        return EQCCTP(sampling_rate=100, norm="std", norm_amp_per_comp=False,
                      norm_detrend=False)
    return BasicPhaseAE(in_channels=3, classes=3, phases="NPS", sampling_rate=100)


def raw_outputs(model, batch, candidate, *, logits=False):
    import torch
    # The exact native preprocessing receives only waveform, never target,
    # phase status, arrival time, crop provenance, or graph labels.
    waveform = model.annotate_batch_pre(batch["waveform"], {})
    if candidate == "M05":
        if logits:
            raise ValueError("EQCCTP exposes native probabilities, not logits")
        output = model(waveform)
    else:
        output = model(waveform, logits=logits)
    spec = FAMILIES[candidate]
    expected = (len(waveform), spec["classes"], spec["samples"])
    if tuple(output.shape) != expected or not torch.isfinite(output).all():
        raise RuntimeError("Invalid native " + candidate + " output shape/values")
    if not logits and (torch.any(output < 0) or torch.any(output > 1)):
        raise RuntimeError("Native probabilities outside [0,1]")
    return output


def loss_sum(model, batch, candidate):
    import torch
    if candidate == "M05":
        output = raw_outputs(model, batch, candidate)[:, 0]
        element = torch.nn.functional.binary_cross_entropy(
            output, batch["target"][:, 0], reduction="none")
    else:
        output = raw_outputs(model, batch, candidate, logits=True)
        element = -(batch["target"] * torch.log_softmax(output, dim=1)).sum(dim=1)
    use = batch["loss_mask"].to(element.dtype)
    return (element * use).sum(), use.sum()


def p_probabilities(model, waveform, candidate):
    """Shared label-free native forward for a later separately locked DEV job."""
    output = raw_outputs(model, {"waveform": waveform}, candidate)
    return output[:, FAMILIES[candidate]["P_index"]]
