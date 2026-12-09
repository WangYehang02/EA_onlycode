import numpy as np
from scipy.signal import find_peaks
FEATURES=range(8)

def logit(x):
    x = np.clip(x, 1e-6, 1 - 1e-6)
    return np.log(x) - np.log1p(-x)

def peak_ids(curves, ranking, valid, separation, k=32):
    raw = []
    for c in curves:
        values = np.where(valid, c, -1.)
        ids, _ = find_peaks(values, distance=separation)
        if valid.any():
            ids = np.unique(np.r_[ids, np.argmax(values)])
        raw.extend(int(x) for x in ids if valid[x])
    out = []
    for i in sorted(set(raw), key=lambda i: (-float(ranking[i]), i)):
        if all(abs(i - j) >= separation for j in out):
            out.append(i)
        if len(out) >= k:
            break
    return out

def row_candidates(pp, ps, qp, valid, separation, k=32):
    fused = .5 * (pp.astype(float) + qp.astype(float))
    primary = [fused, ps.astype(float)]
    ids = [peak_ids([pp, qp, fused], fused, valid, separation, k),
           peak_ids([ps], ps, valid, separation, k)]
    times = np.full((2, k), np.nan)
    features = np.zeros((2, k, len(FEATURES)), np.float32)
    for phase in range(2):
        c = primary[phase]
        maximum = max(float(c[valid].max()), 1e-12) if valid.any() else 1.
        def mean(i, radius):
            lo, hi = max(0, i - radius), min(len(valid), i + radius + 1)
            m = valid[lo:hi]
            return float(c[lo:hi][m].mean()) if m.any() else 0.
        for j, i in enumerate(ids[phase]):
            m1, m5 = mean(i, 10), mean(i, 50)
            features[phase, j] = [logit(c[i]), logit(pp[i]), logit(ps[i]), logit(qp[i]),
                                  np.log(m1 + 1e-8), np.log(m5 + 1e-8),
                                  np.log((float(c[i]) + 1e-8) / (m5 + 1e-8)),
                                  np.log((float(c[i]) + 1e-8) / maximum)]
            times[phase, j] = i / 100.
    return times, features
