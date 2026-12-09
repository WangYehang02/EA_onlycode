import math
import torch
from torch import nn
from torch.nn import functional as F
CHANNELS=24

def time_features(delta):
    return torch.stack((torch.tanh(delta / 5), torch.log1p(delta.abs()).clamp(max=8) / 8), dim=-1)

class Ranker(nn.Module):
    def __init__(self, multi):
        super().__init__()
        self.multi = multi
        self.wave = nn.Sequential(nn.Conv1d(6, 16, 7, stride=2, padding=3), nn.GELU(),
                                  nn.Conv1d(16, 16, 5, stride=2, padding=2), nn.GELU(),
                                  nn.AdaptiveAvgPool1d(3), nn.Flatten(), nn.Linear(48, CHANNELS))
        self.phase = nn.Embedding(2, CHANNELS)
        self.probability = nn.Linear(1, CHANNELS)
        self.cross_lag = nn.Sequential(nn.Linear(2, 12), nn.GELU(), nn.Linear(12, 1))
        self.local = nn.Sequential(nn.Linear(CHANNELS * 2, CHANNELS), nn.GELU(), nn.Linear(CHANNELS, 2))
        if multi:
            self.edge = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 1))
            self.output = nn.Sequential(nn.Linear(CHANNELS * 2 + 2, CHANNELS), nn.GELU(), nn.Linear(CHANNELS, 2))

    def encode(self, x, probability):
        shape = x.shape[:-2]
        phase = self.phase.weight.view(*([1] * (len(shape) - 2)), 2, 1, CHANNELS)
        return torch.tanh(self.wave(x.flatten(0, -3)).reshape(*shape, CHANNELS) + phase +
                          self.probability(probability.clamp(-10, 10)[..., None] / 5))

    @staticmethod
    def waveform_similarity(x, r):
        # We compare unsigned phase-onset envelopes, allowing polarity differences.
        # Candidate peak pairs supply the coarse shift. Evaluate five local shifts
        # inside the aligned patches without reading catalogue arrival predictions.
        target = torch.stack((x[..., 0, :].abs(), x[..., 1:3, :].square().sum(-2).sqrt()), dim=-2)
        ref = torch.stack((r[..., 0, :].abs(), r[..., 1:3, :].square().sum(-2).sqrt()), dim=-2)
        target = target[..., 8:-8]
        target = F.normalize((target - target.mean(-1, keepdim=True)).flatten(-2), dim=-1)
        centered = ref.unfold(-1, target.shape[-1] // 2, 4)
        centered = centered - centered.mean(-1, keepdim=True)
        centered = F.normalize(centered.transpose(-3, -2).flatten(-2), dim=-1)
        return torch.einsum("bpkc,brpjsc->bpkrjs", target, centered)

    def forward(self, batch):
        x, t, p = (batch[key] for key in ("x", "t", "p"))
        node = self.encode(x, p)
        valid = torch.isfinite(t)
        t = t.nan_to_num()
        delta = (t.flip(1).unsqueeze(-2) - t.unsqueeze(-1))
        delta = delta * delta.new_tensor([1, -1])[None, :, None, None]
        other = self.cross_lag(time_features(delta)).squeeze(-1) + p.flip(1).unsqueeze(-2) / 5
        other_valid = valid.flip(1).unsqueeze(-2) & (delta >= 0)
        this_local_attention = other.masked_fill(~other_valid, -100).softmax(-1) * other_valid
        local_ref = torch.einsum("bpkj,bpjd->bpkd", this_local_attention, node.flip(1))
        output = self.local(torch.cat((node, local_ref), dim=-1))
        if self.multi:
            r = self.encode(batch["rx"], batch["rp"])
            dt = batch["rt"].nan_to_num().permute(0, 2, 1, 3).unsqueeze(2)
            dt = dt + batch["dt"][:, None, None, :, None] - t[:, :, :, None, None]
            km = torch.log1p(batch["rd"]).clamp(max=9)[:, None, None, :, None].expand_as(dt) / 9
            shift = self.waveform_similarity(x, batch["rx"])
            edge = torch.cat((time_features(dt), km[..., None], shift), dim=-1)
            energy = self.edge(edge).squeeze(-1) + torch.einsum("bpkd,brpjd->bpkrj", node, r) / math.sqrt(CHANNELS)
            ref_valid = torch.isfinite(batch["rt"]) & batch["rm"][:, :, None, None]
            ref_valid = ref_valid.permute(0, 2, 1, 3).unsqueeze(2)
            if self.training:
                # Preserve the local fallback on sparse or uninformative records.
                station_keep = torch.rand_like(batch["dt"]) > 0.15
                ref_valid = ref_valid & station_keep[:, None, None, :, None]
            attention = energy.masked_fill(~ref_valid, -100).flatten(-2).softmax(-1).reshape_as(energy)
            attention = attention * ref_valid
            ref_context = torch.einsum("bpkrj,brpjd->bpkd", attention, r)
            alignment = (attention * shift.max(-1).values).sum((-1, -2))
            effective = attention.sum(-1).square().sum(-1)
            evidence = torch.cat((node, ref_context, alignment[..., None], effective[..., None]), dim=-1)
            output = output + self.output(evidence) * ref_valid.any((-1, -2))[..., None]
        return output[..., 0] + p / 3, 0.065 * output[..., 1].tanh()
