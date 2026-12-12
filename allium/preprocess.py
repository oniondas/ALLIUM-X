"""Preprocessing: quality masking, per-quarter normalisation, outlier handling,
and projection onto a uniform cadence grid.

Kepler long cadence is uniform in cadence number to within ~1 s, so every
observation is assigned to an integer grid index i = round((t - t_ref)/dt).
Missing cadences carry zero weight; nothing is interpolated.
"""
from __future__ import annotations
import numpy as np

KEPLER_DT = 0.0204335838  # days (29.4244 min)
KEPLER_BITMASK = 1130799 | 128  # lightkurve 'default' + manual exclude


def _running_median(x, w):
    from scipy.ndimage import median_filter
    return median_filter(x, size=w, mode="nearest")


def mad_std(x):
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def clean(lc: dict, bitmask: int = KEPLER_BITMASK, clip_hi: float = 4.0, clip_lo_single: float = 8.0):
    """Return t, f (relative flux, ~1), q (quarter id) after masking.

    * quality flags & non-finite removed
    * each quarter divided by its median
    * upward outliers (> clip_hi sigma above a 13-cadence running median) removed:
      transits only go down, so this is signal-safe
    * isolated single-cadence downward outliers (> clip_lo_single sigma below the running
      median while both neighbours are consistent) removed: a transit lasts >= ~3 cadences
      for all searched durations, so these are cosmic rays / glitches.
    """
    t, f, q = lc["time"], lc["flux"].astype(float), lc["quarter"]
    m = np.isfinite(t) & np.isfinite(f) & ((lc["quality"] & bitmask) == 0)
    t, f, q = t[m], f[m], q[m]
    out_t, out_f, out_q = [], [], []
    for qq in np.unique(q):
        s = q == qq
        tt, ff = t[s], f[s]
        if tt.size < 100:
            continue
        ff = ff / np.nanmedian(ff)
        rm = _running_median(ff, 13)
        r = ff - rm
        sig = mad_std(np.diff(ff)) / np.sqrt(2)
        keep = r < clip_hi * sig
        low = r < -clip_lo_single * sig
        nb = np.zeros_like(low)
        nb[1:-1] = (np.abs(r[:-2]) < 3 * sig) & (np.abs(r[2:]) < 3 * sig)
        keep &= ~(low & nb)
        out_t.append(tt[keep]); out_f.append(ff[keep]); out_q.append(np.full(keep.sum(), qq, np.int16))
    if not out_t:
        return None
    return np.concatenate(out_t), np.concatenate(out_f), np.concatenate(out_q)


def to_grid(t, f, q, dt=KEPLER_DT):
    """Place samples on a uniform grid. Returns dict with grid arrays (NaN where missing)."""
    t0 = t.min()
    idx = np.rint((t - t0) / dt).astype(np.int64)
    n = idx.max() + 1
    F = np.full(n, np.nan)
    Q = np.full(n, -1, np.int16)
    F[idx] = f
    Q[idx] = q
    T = t0 + np.arange(n) * dt
    # white-noise level per quarter from point-to-point scatter (robust)
    W = np.zeros(n)
    for qq in np.unique(q):
        s = Q == qq
        fs = F[s]
        d = np.diff(fs)
        sig = mad_std(d) / np.sqrt(2)
        W[s & np.isfinite(F)] = 1.0 / sig**2
    F[~np.isfinite(F)] = 0.0
    return {"t": T, "f": F, "w": W, "q": Q, "t0": t0, "dt": dt}
