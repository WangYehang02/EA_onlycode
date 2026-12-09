import numpy as np
OFFSETS=np.arange(-40,41,2)

def patches(wave, p, s, q, valid, times):
    center = np.rint(np.nan_to_num(times, nan=-100) * 100).astype(int)
    positions = center[..., None] + OFFSETS
    clamped = np.clip(positions, 0, len(valid) - 1)
    mask = valid[clamped] & (positions >= 0) & (positions < len(valid)) & np.isfinite(times[..., None])
    x = wave[:, clamped].transpose(1, 2, 0, 3).copy()
    count = np.maximum(mask.sum(axis=-1, keepdims=True), 1)[..., None, :]
    valid_channel = mask[..., None, :]
    x = np.where(valid_channel, x, 0)
    x -= x.sum(axis=-1, keepdims=True) / count
    x = np.where(valid_channel, x, 0)
    rms = np.sqrt((x ** 2).sum(axis=(-1, -2), keepdims=True) / (3 * count))
    x = np.clip(x / np.maximum(rms, 1e-10), -12, 12)
    ps = np.stack([(0.5 * (p + q))[clamped], s[clamped]], axis=-2)
    ps = np.where(valid_channel, ps, 0)
    return np.concatenate([x, ps, valid_channel], axis=-2).astype(np.float16)
