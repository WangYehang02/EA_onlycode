from collections import defaultdict
from hashlib import sha256
import numpy as np
from scipy.special import logit, logsumexp
import torch
from torch import nn
from torch.nn import functional as F

from ._modules import module
from .settings import DATASETS

FIELDS = (
    "point",
    "mass",
    "other_point",
    "other_mass",
    "shift_point",
    "shift_mass",
    "shift_other_point",
    "shift_other_mass",
)
MIN_SITE = 2
MAX_SITE = 8
MAX_KM = 50.0
MIN_OVERLAP = 0.8
ENERGY_RANGES = (
    slice(26, 55, None),
    slice(55, 69, None),
    slice(69, 91, None),
    slice(91, 119, None),
)
PER_KM = 0.13
MAX_DONORS = 4
MIN_DONORS = 2
STEP = 2.0
VIEWS = ("joint", "P_only", "S_shift", "joint_shift")
BATCH = 192
ROUTING_SALT = "m06/P/paired_receiver_clock/20261204/freezed_CAL"
BOUNDS = (0.1000001, 0.25, 0.5, 5.0, 15.0, 30.0)
ALT = 3
WAVE_SUPPORT = 0.12
WAVE_RATIO = 0.7
WAVE_SEPARATION = 0.2
CLOCK_SHIFT = 2.0
VOTE_MIN = 0.25
VOTE_GAIN = 0.08
NEIGHBOR_COUNT = 2
THRESHOLD = 5.0
OBS = (
    "trace_id",
    "event_id",
    "physical_site_id",
    "station_latitude",
    "station_longitude",
    "trace_start_epoch_s",
    "n_samples",
    "sampling_rate_hz",
)
OFFSETS = np.arange(-64, 65)
TEMPO = np.array([0.55, 0.65, 0.75])
RISK = np.array([0.25, 0.25, 0.50], dtype=np.float32)


def finite_value(value):
    return np.nan if value is None else float(value)


def opaque(value):
    return None if value is None or not str(value).strip() else str(value)


def distance(center, points):
    q, p = np.deg2rad(center), np.deg2rad(points)
    delta = p - q
    angle = (
        np.sin(delta[:, 1] / 2) ** 2
        + np.cos(q[1]) * np.cos(p[:, 1]) * np.sin(delta[:, 0] / 2) ** 2
    )
    return 12742.0176 * np.arcsin(np.sqrt(np.clip(angle, 0.0, 1.0)))


def observable_arrays(rows, component):
    coordinates = np.array(
        [
            [finite_value(row[k]) for k in ("station_longitude", "station_latitude")]
            for row in rows
        ]
    )
    starts = np.array([finite_value(row["trace_start_epoch_s"]) for row in rows])
    count = np.array([finite_value(row["n_samples"]) for row in rows])
    rate = np.array([finite_value(row["sampling_rate_hz"]) for row in rows])
    duration = np.divide(count, rate, out=np.full(len(rows), np.nan), where=rate > 0)
    groups = [
        (
            None
            if opaque(row["event_id"]) is None
            else (component[i], str(row["event_id"]))
        )
        for i, row in enumerate(rows)
    ]
    names = [opaque(row["physical_site_id"]) for row in rows]
    physical = np.isfinite(coordinates).all(1) & (
        abs(coordinates) <= [180.0, 90.0]
    ).all(1)
    physical &= np.isfinite(starts) & np.isfinite(duration) & (duration > 0)
    return groups, names, coordinates, starts, duration, physical


def connect(a, groups, site, xy, start, end, can_query):
    graph = {}
    for parts in groups.values():
        if len(parts) <= MIN_SITE:
            continue
        group = np.asarray(parts)
        assert (
            len(np.unique(a["group"][group])) == 1
            and len(np.unique(a["model_index"][group])) == 1
        )
        if len(set(site[group])) <= MIN_SITE:
            continue
        for i in group[can_query[group]]:
            dd = distance(xy[i], xy[group])
            # Each donor is a distinct receiver in the same observed event.
            span = np.minimum(end[i], end[group]) - np.maximum(start[i], start[group])
            visible = (site[group] != site[i]) & (dd <= MAX_KM) & (span >= MIN_OVERLAP)
            order = np.flatnonzero(visible)
            order = order[
                np.lexsort((a["position"][group[order]], -span[order], dd[order]))
            ]
            donors, seen = [], set()
            for j in order:
                k = group[j]
                if site[k] in seen:
                    continue
                donors.append(j)
                seen.add(site[k])
                if len(donors) == MAX_SITE:
                    break
            if len(donors) < MIN_SITE:
                continue
            pos = group[donors]
            geographic = dd[donors]
            p = a["control"][:, 0]
            offset = (start[i] - start[pos]) + p[i] - p[pos]
            peer_range = np.stack([distance(xy[j], xy[pos]) for j in pos])
            remote_agreement = np.exp(
                -abs(offset[:, None] - offset[None]) / (0.5 + 0.2 * peer_range)
            )
            coherence = (remote_agreement.sum(1) - 1.0) / (len(pos) - 1.0)
            distance_weight = np.exp(-geographic / 20.0)
            mixer = (0.2 + 0.8 * coherence) * distance_weight
            weight = mixer / mixer.sum()
            assert i not in pos and len(np.unique(site[pos])) == len(pos)
            graph[int(i)] = (pos, geographic, offset, weight, float(coherence.mean()))
    return graph


def packet(wave, observed, t, shift):
    centers = 100.0 * np.stack((t, t + shift), axis=1)
    lo = np.floor(centers).astype(np.intp)
    position = lo[:, :, None] + OFFSETS
    possible = (position[..., 0] >= 0) & (position[..., -1] + 1 < len(observed))
    safe = np.clip(position, 0, len(observed) - 2)
    shared = (possible & (observed[safe] & observed[safe + 1]).all(2)).all(1)
    slots = safe[shared]
    remainder = (centers - lo)[shared, :, None]
    first = wave[:, slots].transpose(1, 2, 0, 3)
    later = wave[:, slots + 1].transpose(1, 2, 0, 3)
    samples = first + remainder[:, :, None] * (later - first)
    level = np.max(abs(samples), axis=(1, 2, 3))
    peak = np.where(level > 0.0, level, 1.0).astype(np.float32)
    reduced = (samples / peak[:, None, None, None]).astype(np.float16)
    assert np.isfinite(reduced).all() and np.isfinite(peak).all()
    return shared, reduced, peak


def point_and_tolerance(curves, mask, times, valid):
    point, mass = np.full(times.shape, np.nan), np.full(times.shape, np.nan)
    for ph, k in np.argwhere(valid & np.isfinite(times)):
        position = 100.0 * times[ph, k]
        first = int(np.floor(position))
        right = position - first
        if (
            first < 10
            or first + 12 > len(mask)
            or not mask[first - 10 : first + 12].all()
        ):
            continue
        y = curves[ph]
        interp = (1.0 - right) * y[first - 10 : first + 11] + right * y[
            first - 9 : first + 12
        ]
        point[ph, k] = interp[10]
        mass[ph, k] = interp.mean(dtype=np.float64)
    return point, mass


def candidate_features(model, wave, mask, time, legal, shift, device):
    predict_record = module("baseline_inference_core").predict_record

    if not mask.any():
        return tuple(np.full(time.shape, np.nan) for _ in FIELDS)
    curve, observed = predict_record(
        model, wave, mask, "eqtransformer", 6000, device, 4
    )
    assert observed.shape == mask.shape and np.array_equal(mask, observed)
    assert curve.shape == (2, len(mask)) and np.isfinite(curve[:, mask]).all()
    return (
        *point_and_tolerance(curve, mask, time, legal),
        *point_and_tolerance(curve[::-1], mask, time, legal),
        *point_and_tolerance(curve, mask, time + shift, legal),
        *point_and_tolerance(curve[::-1], mask, time + shift, legal),
    )


def eligible(a):
    t, keep = a["times"], a["control"]
    good = a["valid"] & np.isfinite(t)
    for column in FIELDS:
        good &= np.isfinite(a[column])
    good &= np.isfinite(a["NP_probability"]) & (t >= 0.0)
    unique = good.copy()
    for k in range(1, t.shape[2]):
        same = abs(t[:, :, :k] - t[:, :, k, None]) <= 1.0e-6
        unique[:, :, k] &= ~(same & good[:, :, :k]).any(axis=2)
    p, s = keep.T
    order = np.stack(
        (
            (t[:, 0] < s[:, None]) | ~np.isfinite(s[:, None]),
            (t[:, 1] > p[:, None]) | ~np.isfinite(p[:, None]),
        ),
        axis=1,
    )
    return unique, unique & order & ~np.isfinite(keep[:, :, None])


def candidate_fields(a, kept):
    expected = a["control"][:, :, None]
    original = a["times"]
    observed, _ = eligible(a)
    present = np.isfinite(expected)
    same = (abs(original - expected) <= 1.0e-6) & observed
    runtime = np.concatenate((expected, original), axis=2)
    allowed = np.concatenate((present, observed & ~same), axis=2) & kept[:, None, None]
    signal = {}
    for name in ("NP_probability", *FIELDS):
        v = a[name]
        retained = np.where(same, v, -np.inf).max(2, keepdims=True)
        values = np.concatenate((retained, v), axis=2)
        supported = np.concatenate((same.any(axis=2, keepdims=True), observed), axis=2)
        signal[name] = np.where(allowed & supported, values, np.nan)
    assert np.array_equal(runtime[:, :, 0], a["control"], equal_nan=True)
    assert all(
        np.isfinite(x[allowed[..., 1:]]).all()
        for x in [v[..., 1:] for v in signal.values()]
    )
    return runtime, allowed, signal


def waveform(a, name):
    probability = np.clip(np.nan_to_num(a[name], nan=0.5), 1e-4, 1.0 - 1e-4)
    return logit(probability) / 4.0


def unary_features(a, view):
    time, ok = a["times"], a["legal"]
    movement = np.where(ok, time - a["control"][:, :, None], 0.0)
    shift = np.log1p(abs(movement)) / 4.0
    p = waveform(a, "NP_probability")
    supported = np.isfinite(a["NP_probability"])
    x = [
        p,
        p - p[:, :, :1],
        supported,
        np.arange(time.shape[2]) == 0,
        shift,
        np.sign(movement) * shift,
        np.log1p(np.maximum(np.where(ok, time, 0.0), 0.0)) / 4.0,
    ]
    if view != "np":
        prefix = "shift_" if view == "shifted" else ""
        eqt = waveform(a, prefix + "mass")
        point = waveform(a, prefix + "point")
        other = waveform(a, prefix + "other_mass")
        x.extend(
            (
                eqt,
                eqt - eqt[:, :, :1],
                point,
                eqt - other,
                np.isfinite(a[prefix + "mass"]),
            )
        )
    return np.stack(np.broadcast_arrays(*x), axis=-1).astype(np.float64)


def unary(a, ds):
    t = a["times"]
    valid = a["legal"]
    lag = a["control"][:, 1] - a["control"][:, 0]
    signed_lag = np.sign(lag) * np.log1p(abs(lag))
    signed_lag = np.where(np.isfinite(signed_lag), signed_lag / 4.0, 0.0)
    m = np.empty((*t.shape, 6), dtype=np.float32)
    m[..., 0] = np.arange(2)[None, :, None]
    m[..., 1] = signed_lag[:, None, None]
    m[..., 2:] = np.eye(len(DATASETS))[tuple(DATASETS).index(ds)]
    x = np.concatenate((unary_features(a, "lag").astype(np.float32), m), axis=-1)
    assert np.isfinite(x[valid]).all()
    return x


def centered(z):
    v = z - z.mean(axis=-1, keepdims=True)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-6)


def descriptors(window):
    # Three-component envelope and first-difference envelope are insensitive to orientation and polarity.
    value = window.astype(np.float32)
    grad = value[..., 2:] - value[..., :-2]
    envelope = np.sqrt(np.mean(value**2, axis=-2))
    impulse = np.sqrt(np.mean(grad**2, axis=-2))
    e = np.stack([np.mean(envelope[..., m], axis=-1) for m in ENERGY_RANGES], axis=-1)
    g = np.stack([np.mean(impulse[..., m], axis=-1) for m in ENERGY_RANGES], axis=-1)
    shape = np.concatenate(
        (
            centered(envelope[..., 44:116].reshape(*e.shape[:-1], 12, 6).mean(-1)),
            centered(impulse[..., 43:115].reshape(*e.shape[:-1], 12, 6).mean(-1)),
        ),
        axis=-1,
    )
    local = np.log(
        (np.concatenate((e, g), axis=-1) + 0.002)
        / (np.maximum(e.max(-1, keepdims=True), 0.002))
    )
    return local.clip(-7.0, 3.0).astype(np.float32), shape.astype(np.float32) / np.sqrt(
        2.0
    )


def clock_data(t, recipient, a, donors, distance, weights, offset):
    dp = t[:, None] + offset[None, :] - a["control"][donors, 0]
    ds = recipient[1] + offset - a["control"][donors, 1]
    widths = 0.22 + PER_KM * distance
    residual = dp[:, :, None] - ds[None, :, None] * TEMPO
    lag = np.exp(-abs(residual) / widths[None, :, None])
    clock = np.exp(-abs(dp) / (0.45 + PER_KM * distance))
    bound = abs(dp) <= 0.55 + distance / 2.0
    concise = np.column_stack(
        (
            (lag * weights[None, :, None]).sum(1),
            lag.max(1),
            (clock * weights).sum(1),
            (bound * weights).sum(1),
            np.maximum(0.0, abs(dp) - distance / 2.0).min(1),
        )
    )
    return concise.astype(np.float32), lag[:, :, 1]


def timing(t, control, donor, offset, distance, weight, p_shift, s_shift):
    dp = t[:, None] + offset[None, :] - donor[None, :, 0] - p_shift[None, :]
    ds = control[1] + offset - donor[:, 1] - s_shift
    s = 0.22 + PER_KM * distance
    residual = dp[:, :, None] - ds[None, :, None] * TEMPO
    agree = np.exp(-abs(residual) / s[None, :, None])
    only = np.exp(-abs(dp) / (0.45 + PER_KM * distance))
    bounds = abs(dp) <= 0.55 + distance / 2.0
    x = np.column_stack(
        (
            (agree * weight[None, :, None]).sum(1),
            agree.max(1),
            (only * weight).sum(1),
            (bounds * weight).sum(1),
            np.maximum(0.0, abs(dp) - distance / 2.0).min(1),
        )
    )
    return x.astype(np.float32)


def controls(a, parent, graph, start, end):
    size = end - start
    common = np.zeros_like(parent["support"])
    query = np.zeros(len(common), bool)
    counts = np.zeros(len(common), np.int8)
    context = np.zeros((len(common), 2), np.float32)
    arr = {key: np.zeros((*common.shape, 9), np.float32) for key in VIEWS}
    unchanged = 0
    filtered = 0
    for i in np.flatnonzero(parent["query"]):
        donors, d, w, offset, _ = graph[int(i)]
        c = a["control"][donors]
        by_index = np.where(a["position"][donors] % 2 == 0, STEP, -STEP)
        forward = (
            (c[:, 0] + by_index >= 0.0)
            & (c[:, 1] + by_index < size[donors])
            & (c[:, 1] + by_index > c[:, 0])
        )
        backward = (
            (c[:, 0] - by_index >= 0.0)
            & (c[:, 1] - by_index < size[donors])
            & (c[:, 1] - by_index > c[:, 0])
        )
        ok = forward | backward
        used = by_index * np.where(forward, 1.0, -1.0)
        if ok.sum() < MIN_DONORS:
            filtered += 1
            continue
        distance, weight = d[ok], w[ok]
        weight = weight / weight.sum()
        offset = offset[ok]
        delta = used[ok]
        zero = np.zeros_like(delta)
        values = parent["times"][i]
        supported = parent["support"][i]
        assert supported[0] and supported.sum() > 1
        t = values[supported]
        nominal = timing(
            t, a["control"][i], c[ok], offset, distance, weight, zero, zero
        )
        if ok.all():
            np.testing.assert_allclose(
                nominal, parent["clock"][i, supported], rtol=0.0, atol=3.0e-6
            )
            unchanged += 1
        arr["joint"][i, supported] = nominal
        arr["P_only"][i, supported, 6:] = nominal[:, 6:]
        arr["S_shift"][i, supported] = timing(
            t, a["control"][i], c[ok], offset, distance, weight, zero, delta
        )
        arr["joint_shift"][i, supported] = timing(
            t, a["control"][i], c[ok], offset, distance, weight, delta, delta
        )
        common[i] = supported
        query[i] = True
        counts[i] = len(delta)
        context[i] = [len(delta) / 4.0, (distance @ weight) / 50.0]
    return arr, common, query, counts, context, unchanged, filtered


def features(a, view, use):
    local = a["local"][use]
    zero = np.zeros((*local.shape[:2], 6), np.float32)
    meta = np.broadcast_to(a["receiver_context"][use, None, :], (*local.shape[:2], 2))
    x = np.concatenate((local, a[view][use], zero, meta), axis=-1)
    return np.where(a["support"][use, :, None], x, 0.0).astype(np.float32)


class Ranker(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.record = nn.Sequential(
            nn.Linear(width, 48),
            nn.LayerNorm(48),
            nn.SiLU(),
            nn.Linear(48, 32),
            nn.SiLU(),
        )
        self.compare = nn.Sequential(
            nn.Linear(32 * 4, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
        )
        self.rank = nn.Linear(32, 1)
        self.outcome = nn.Linear(32, 4)
        self.tail = nn.Linear(32, 3)

    def forward(self, x, valid):
        h = self.record(x)
        count = valid.sum(1).clamp(min=1)
        mean = (h * valid[..., None]).sum(1) / count[:, None]
        peak = h.masked_fill(~valid[..., None], -1.0e3).max(1).values
        early = h[:, :1].expand_as(h)
        other = (peak - mean)[:, None].expand_as(h)
        context = self.compare(torch.cat((h, early, h - early, other), dim=-1))
        return self.rank(context)[..., 0], self.outcome(context), self.tail(context)


def tensor(a, index, device):
    return torch.from_numpy(a[index]).to(device)


@torch.inference_mode()
def proposals(model, x, avail, clock, other, device):
    n, k = clock.shape
    a = np.where(avail, clock, np.nan)
    eligible = avail & (a < other[:, None])
    eligible[:, 0] = False
    order = np.full((n, k), -np.inf, np.float32)
    state = np.zeros((n, k, 4), np.float32)
    tail = np.zeros((n, k, 3), np.float32)
    for j in range(0, len(x), BATCH):
        s = slice(j, j + BATCH)
        l, p, u = model(tensor(x, s, device), tensor(avail, s, device))
        order[s] = l.cpu().numpy()
        state[s] = p.softmax(dim=-1).cpu().numpy()
        tail[s] = u.sigmoid().cpu().numpy()
    first = np.argsort(-np.where(eligible, order, -np.inf), axis=1, kind="stable")[
        :, :3
    ]
    use = np.zeros(order.shape, bool)
    np.put_along_axis(use, first, np.take_along_axis(eligible, first, axis=1), axis=1)
    grid = np.where(use, state[..., 2] - state[..., 1] - 0.35 * (tail @ RISK), -np.inf)
    i = np.arange(n)
    picked = grid.argmax(1)
    have = use[i, picked]
    score = grid[i, picked]
    native = np.where(have, clock[i, picked], np.nan)
    step = np.where(have, native - clock[:, 0], 0.0)
    ifaces = np.where(have[:, None], state[i, picked], 0.0)
    r = np.where(have[:, None], tail[i, picked], 0.0)
    row_rank = np.where(have, order[i, picked], 0.0)
    depth = np.where(have, np.sum(eligible, axis=1), 0.0)
    t = np.where(have, other - native, 0.0)
    original = x[:, 0]
    relative = x[i, picked] - original
    matrix = np.column_stack(
        (
            ifaces,
            r,
            np.where(have, score, 0.0),
            row_rank,
            np.log1p(abs(step)),
            np.sign(step) * np.log1p(abs(step)),
            np.log1p(depth),
            np.log1p(np.maximum(t, 0.0)),
            original,
            relative,
        )
    )
    assert np.isfinite(matrix).all()
    top = np.where(
        np.take_along_axis(eligible, first, axis=1),
        np.take_along_axis(a, first, axis=1),
        np.nan,
    )
    return native, score, matrix, top, have


def use_action(matrix, gate, selected):
    z = np.clip(
        (matrix - np.asarray(gate["mean"])) / np.asarray(gate["scale"]), -8.0, 8.0
    )
    f = np.column_stack((np.ones(len(z)), z)) @ np.asarray(gate["coefficient"])
    prob = np.exp(f - logsumexp(f, axis=1, keepdims=True))
    j = matrix[:, 4:7] @ RISK
    return np.where(selected, prob[:, 1] - prob[:, 2] - 0.35 * j, -np.inf)


def top_count(mask, margin, count):
    eligible = np.flatnonzero(mask)
    chosen = np.zeros(len(mask), bool)
    chosen[eligible[np.argsort(-margin[eligible], kind="stable")[:count]]] = True
    return chosen


def take(scores, config):
    cut = config["cut"]
    if cut is None:
        return np.zeros(len(scores), bool)
    return top_count(
        np.isfinite(scores) & (scores > cut),
        scores,
        int(np.floor(len(scores) * config["rate"])),
    )


class ClockNet(nn.Module):
    def __init__(self, width, use_wave):
        super().__init__()
        self.use_wave = use_wave
        self.wave_net = nn.Sequential(
            nn.Conv1d(6, 16, 9, stride=2, padding=4),
            nn.SiLU(),
            nn.Conv1d(16, 24, 7, stride=2, padding=3),
            nn.SiLU(),
            nn.Conv1d(24, 24, 5, stride=2, padding=2),
            nn.SiLU(),
        )
        self.wave_head = nn.Sequential(nn.Flatten(), nn.Linear(24 * 8, 32), nn.SiLU())
        self.predict = nn.Sequential(
            nn.Linear(width + 32, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, len(BOUNDS)),
        )

    def forward(self, features, waveform):
        if self.use_wave:
            x = self.wave_net(torch.cat((waveform, waveform.abs()), dim=1))
            pooled = torch.cat(
                (F.adaptive_avg_pool1d(x, 4), F.adaptive_max_pool1d(x, 4)), dim=2
            )
            wave = self.wave_head(pooled)
        else:
            wave = features.new_zeros((len(features), 32))
        return self.predict(torch.cat((features, wave), dim=1))


def individual(t, target, donor, offset, km, phase, p_shift, s_shift):
    if phase == 0:
        dp = t[:, None] + offset[None, :] - donor[None, :, 0] - p_shift[None, :]
        ds = target[1] + offset - donor[:, 1] - s_shift
        gap = dp[..., None] - ds[None, :, None] * TEMPO
        diff = np.abs(dp)
        distance_scale = 0.55 + 0.22 * km
    else:
        dp = target[0] + offset - donor[:, 0] - p_shift
        ds = t[:, None] + offset[None, :] - donor[None, :, 1] - s_shift[None, :]
        gap = dp[None, :, None] - ds[..., None] * TEMPO
        diff = np.abs(ds)
        distance_scale = 0.75 + 0.30 * km
    profile = np.exp(-abs(gap) / (0.22 + PER_KM * km[None, :, None])).mean(2)
    same = np.exp(-diff / distance_scale[None, :])
    return profile * np.sqrt(same)


def diverse_nominations(times, mask, raw):
    result = np.full((len(times), ALT), np.nan)
    for j in np.flatnonzero(mask.any(1)):
        good = np.flatnonzero(mask[j])
        ordered = good[np.argsort(-raw[j, good], kind="stable")]
        additions = []
        for k in ordered:
            t = times[j, k]
            if all(abs(t - v) >= WAVE_SEPARATION - 1.0e-7 for v in additions):
                additions.append(t)
            if len(additions) == ALT:
                break
        result[j, : len(additions)] = additions
    return result


def compare_peer(t, prior, graph):
    pair, offset, km, shift = graph
    query = np.array([prior[0], t])
    zero = np.zeros(len(pair))
    yes = []
    for perturb in (zero, shift):
        val = individual(query, prior, pair, offset, km, 0, perturb, perturb)
        yes.append(int(((val[1] >= VOTE_MIN) & ((val[1] - val[0]) >= VOTE_GAIN)).sum()))
    return yes


def compare_local(a, f, i, accepted, waves, models, device):
    j = int(a["position"][i])
    trace = waves[f"{j:08d}"]
    assert trace.attrs["trace_id"] == a["trace_id"][i]
    wave, valid = trace["wave"][:], trace["valid"][:].astype(bool)
    shift = 0.20 if j % 2 == 0 else -0.20
    all_times = f["times"][i]
    physical = f["support"][i] & (all_times < a["control"][i, 1])
    k = np.flatnonzero(physical)
    share, chip, _ = packet(wave, valid, all_times[k], shift)
    assert share.all()
    assert (k == 0).any()
    at = np.flatnonzero(abs(all_times[k] - accepted) <= 1.0e-6)
    assert len(at) == 1
    meta = torch.from_numpy(f["local"][i, k, :-8]).to(device)
    scores = np.zeros((2, len(k)), np.float32)
    for n, m in enumerate(models):
        z = torch.from_numpy(chip[:, n]).to(device=device, dtype=torch.float32)
        scores[n] = torch.sigmoid(m(meta, z))[:, 0].cpu().numpy()
    flags = []
    for a0 in scores:
        top = diverse_nominations(
            all_times[k][None, :], np.ones((1, len(k)), bool), a0[None, :]
        )[0]
        match = bool((abs(top - accepted) <= WAVE_SUPPORT + 1.0e-7).any())
        valid = bool(a0[at[0]] >= WAVE_RATIO * a0[np.flatnonzero(k == 0)[0]])
        flags.append(match and valid)
    return flags


def donors(a, meta, f, assigned):
    event, site, xy, start, duration, known = observable_arrays(meta, a["group"])
    end = start + duration
    visible = f["live"] & known & np.asarray([s is not None for s in site])
    c = a["control"]
    visible &= (
        np.isfinite(c).all(1)
        & (c[:, 0] >= 0.0)
        & (c[:, 0] < c[:, 1])
        & (c[:, 1] < duration)
    )
    groups = defaultdict(list)
    for i in np.flatnonzero(visible):
        if event[i] is not None:
            groups[event[i]].append(i)
    anchors = dict(
        control=c, group=a["group"], model_index=assigned, position=a["position"]
    )
    graph = connect(
        anchors, groups, np.asarray(site, dtype=object), xy, start, end, visible
    )
    out = {}
    for i, (indices, km, gap, w, confidence) in graph.items():
        ids, km, w = indices[:MAX_DONORS], km[:MAX_DONORS], w[:MAX_DONORS]
        if len(ids) < 2:
            continue
        assert len(set(site[j] for j in ids)) == len(ids)
        assert all(event[j] == event[i] for j in ids)
        assert (assigned[ids] == assigned[i]).all()
        assert (
            np.minimum(end[i], end[ids]) - np.maximum(start[i], start[ids])
            >= MIN_OVERLAP
        ).all()
        off = start[i] - start[ids]
        pair = c[ids]
        phase = np.where(a["position"][ids] % 2 == 0, CLOCK_SHIFT, -CLOCK_SHIFT)
        fwd = (pair[:, 0] + phase >= 0.0) & (pair[:, 1] + phase < duration[ids])
        back = (pair[:, 0] - phase >= 0.0) & (pair[:, 1] - phase < duration[ids])
        keep = fwd | back
        if keep.sum() < NEIGHBOR_COUNT:
            continue
        assert (pair[keep, 0] < pair[keep, 1]).all()
        out[i] = (
            pair[keep],
            off[keep],
            km[keep],
            phase[keep] * np.where(fwd[keep], 1.0, -1.0),
        )
    return out


def model_index(ds, group):
    mapping = {
        g: int.from_bytes(
            sha256(f"{ROUTING_SALT}/{ds}/{g}".encode()).digest()[:8], "big"
        )
        % 3
        for g in np.unique(group)
    }
    return np.array([mapping[g] for g in group], np.int8)


def feature_shapes(a, ds, raw, active, detector, device):
    size = a["times"].shape[2] + 1
    n = len(active)
    t = np.full((n, 2, size), np.nan, np.float64)
    keep = np.zeros(t.shape, bool)
    ph_support = np.zeros((n, 2), bool)
    support = np.zeros((n, size), bool)
    morphology = np.zeros((n, size, 8), np.float32)
    values = {
        k: np.full(t.shape, np.nan, np.float64) for k in ("NP_probability", *FIELDS)
    }
    done = np.zeros(len(active), bool)
    for j in np.flatnonzero(active):
        row = int(a["position"][j])
        source = raw[f"{row:08d}"]
        assert source.attrs["trace_id"] == a["trace_id"][j]
        wave, mask = source["wave"][:], source["valid"][:].astype(bool)
        assert wave.shape == (3, len(mask)) and np.isfinite(wave).all()
        shift = 0.20 if row % 2 == 0 else -0.20
        frame = {
            k: a[k][j : j + 1] for k in ("control", "times", "valid", "NP_probability")
        }
        features = candidate_features(
            detector,
            wave,
            mask,
            frame["times"][0],
            frame["valid"][0],
            shift,
            str(device),
        )
        frame.update({k: v[None] for k, v in zip(FIELDS, features, strict=True)})
        t0, legal, v0 = candidate_fields(frame, np.array([True]))
        t[j], keep[j] = t0[0], legal[0]
        for name in values:
            values[name][j] = v0[name][0]
        both, raw_chips, _ = packet(wave, mask, a["control"][j], shift)
        if both.all():
            positive = abs(raw_chips).max(axis=(1, 2, 3)) > 1.0e-6
            ph_support[j] = positive & np.isfinite(values["mass"][j, :, 0])
        pp = np.flatnonzero(legal[0, 0])
        shared, raw_chips, _ = packet(wave, mask, t0[0, 0, pp], shift)
        p = pp[shared]
        support[j, p] = True
        if len(p):
            morphology[j, p], _ = descriptors(raw_chips[:, 0])
        done[j] = True
    q = dict(control=a["control"], times=t, legal=keep, **values)
    local = unary(q, ds)[:, 0]
    return dict(
        times=t[:, 0],
        legal=keep[:, 0],
        support=support,
        live=ph_support.all(1),
        local=np.concatenate((local, morphology), axis=-1),
        profiled=done,
    )


def receiver_fields(a, obs, receiver, anchor):
    event, site, xy, start, duration, known = observable_arrays(obs, a["group"])
    span = start + duration
    allowed = receiver["live"] & known & np.asarray([k is not None for k in site])
    allowed &= (
        np.isfinite(a["control"]).all(1)
        & (a["control"][:, 0] >= 0.0)
        & (a["control"][:, 0] < a["control"][:, 1])
    )
    allowed &= a["control"][:, 1] < duration
    by_event = defaultdict(list)
    for i in np.flatnonzero(allowed):
        if event[i] is not None:
            by_event[event[i]].append(int(i))
    frozen = dict(
        control=a["control"],
        group=a["group"],
        model_index=anchor,
        position=a["position"],
    )
    graph = connect(
        frozen, by_event, np.asarray(site, dtype=object), xy, start, span, allowed
    )
    n, k = receiver["times"].shape
    reference = np.zeros((n, k, 9), np.float32)
    for i, (donors, km, gap, weight, agreement) in list(graph.items()):
        donors, km, weight = donors[:MAX_DONORS], km[:MAX_DONORS], weight[:MAX_DONORS]
        if len(donors) < 2:
            del graph[i]
            continue
        assert len(np.unique(np.asarray(site, dtype=object)[donors])) == len(donors)
        assert all(event[j] == event[i] for j in donors)
        assert (anchor[donors] == anchor[i]).all()
        assert (
            np.minimum(span[i], span[donors]) - np.maximum(start[i], start[donors])
            >= MIN_OVERLAP
        ).all()
        weight = weight / weight.sum()
        dt = start[i] - start[donors]
        graph[i] = (donors, km, weight, dt, agreement)
        use = receiver["support"][i]
        if use[0] and use.sum() > 1:
            reference[i, use], _ = clock_data(
                receiver["times"][i, use], a["control"][i], a, donors, km, weight, dt
            )
    query = (
        np.array([i in graph for i in range(n)])
        & receiver["support"][:, 0]
        & (receiver["support"].sum(1) > 1)
    )
    old = dict(
        query=query,
        times=receiver["times"],
        support=receiver["support"],
        clock=reference,
    )
    matrices, shared, query, counts, meta, exact, rejected = controls(
        a, old, graph, start, span
    )
    return dict(
        **matrices,
        local=receiver["local"],
        support=shared,
        query=query,
        receiver_count=counts,
        receiver_context=meta,
        times=receiver["times"],
    ), dict(
        receiver_anchor_pool=int(allowed.sum()),
        before_perturbation_common=int(query.sum()) + rejected,
        clock_support=int(query.sum()),
        same_donors=exact,
        removed=rejected,
    )


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_arrays(rows, payload, positions, groups, eligible):
    n = len(rows)
    require(n > 0, "Empty input may not be used as a complete event batch")
    if positions is None:
        positions = [row["position"] for row in rows]
    if groups is None:
        groups = [row["group"] for row in rows]
    positions, groups = np.asarray(positions), np.asarray(groups)
    require(
        positions.shape == groups.shape == (n,) and positions.dtype.kind in ("i", "u"),
        "Supply canonical integer positions and immutable component tokens",
    )
    require(
        len(np.unique(positions)) == n and np.min(positions) >= 0,
        "Observation positions must be nonnegative and unique",
    )
    require(
        groups.dtype.kind in ("i", "u", "U") and all(str(v).strip() for v in groups),
        "Opaque component tokens must be supplied for every row",
    )
    obs = [{key: row.get(key) for key in OBS} for row in rows]
    ids = np.asarray([row["trace_id"] for row in obs])
    require(len(np.unique(ids)) == n, "Duplicate trace identity in one inference batch")
    if "trace_id" in payload:
        np.testing.assert_array_equal(
            payload["trace_id"], ids, err_msg="SourceFreePicker row order"
        )
    strict = np.ones(n, dtype=bool) if eligible is None else np.asarray(eligible)
    require(
        strict.shape == (n,) and strict.dtype.kind == "b", "Invalid eligibility mask"
    )
    data = payload["automatic"]
    control = np.asarray(payload["predicted_time"])
    times = np.asarray(data["times"])
    legal = np.asarray(data["candidate_valid"], dtype=bool) & np.isfinite(times)
    np_score = np.asarray(payload["correctness_probability"])
    require(
        control.shape == (n, 2)
        and times.shape == legal.shape == np_score.shape == (n, 2, 19),
        "Frozen NP candidate packet has wrong tensor axes",
    )
    require(
        np.isfinite(np_score[legal]).all(), "Finite native slot has no NP probability"
    )
    return (
        dict(
            position=positions,
            group=groups,
            trace_id=ids,
            control=control,
            times=times,
            valid=legal,
            NP_probability=np_score,
        ),
        obs,
        strict,
    )


def needs_review(rows, core_predicted):
    picks = np.asarray(core_predicted)
    if picks.shape != (len(rows), 2):
        return True
    dual = (
        np.isfinite(picks).all(axis=1)
        & (picks[:, 0] >= 0.0)
        & (picks[:, 0] < picks[:, 1])
    )
    sites_by_event = {}
    for i in np.flatnonzero(dual):
        row = rows[i]
        e, site = row.get("event_id"), row.get("physical_site_id")
        if e is None or site is None or not str(e).strip() or not str(site).strip():
            continue

        sites = sites_by_event.setdefault(str(e), set())
        sites.add(str(site))
        if len(sites) >= 3:
            return True
    return False


class WaveRows:
    def __init__(self, a, waves, valid, obs):
        self.waves, self.valid = waves, valid
        self.by_pos = {f"{int(p):08d}": i for i, p in enumerate(a["position"])}
        self.ids = a["trace_id"]
        require(len(waves) == len(valid) == len(obs), "Missing waveform slot")
        for row, wave, mask in zip(obs, waves, valid, strict=True):
            length = len(mask)
            require(
                np.shape(wave) == (3, length) and np.asarray(mask).dtype.kind == "b",
                "Use canonical masked [Z,N,E] waves",
            )
            require(
                float(row["sampling_rate_hz"]) == 100.0
                and int(row["n_samples"]) == length,
                "Use the same 100 Hz clock as the NP forward",
            )

    def __getitem__(self, key):
        i = self.by_pos[key]
        return WaveRecord(self.waves[i], self.valid[i], self.ids[i])


class WaveRecord(dict):
    def __init__(self, wave, mask, ident):
        super().__init__(wave=wave, valid=mask)
        self.attrs = {"trace_id": ident}
