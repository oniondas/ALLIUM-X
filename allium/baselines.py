"""Reference search: biweight detrending (wotan) + Box Least Squares (astropy, 'fast').

This is the standard community pipeline (e.g. Hippke et al. 2019 recommend a
time-windowed biweight with window ~3x the longest transit duration).  The period
grid follows Ofir (2014) optimal frequency sampling as used by TLS, with the same
duration set, period range and >= 3 transit requirement as ALLIUM-X so that the
comparison isolates the detection statistic and detrending."""
from __future__ import annotations
import time
import numpy as np
from .preprocess import clean


def ofir_periods(T, Pmin, Pmax, rho_sol=1.0, os_=3):
    # Ofir 2014 eq. 5-7 (frequency grid with uniform phase sampling of the transit duration)
    G = 6.674e-11; Msun = 1.989e30; Rsun = 6.957e8
    R, M = 1.0, rho_sol  # (R=1 Rsun, M=rho Msun) gives density rho_sol
    A = (2 * np.pi) ** (2 / 3) / np.pi * R * Rsun / (G * M * Msun) ** (1 / 3) / (T * 86400 * os_)
    fmin, fmax = 2.0 / (T * 86400), 1.0 / (Pmin * 86400)
    fmin = max(fmin, 1.0 / (Pmax * 86400))
    C = fmin ** (1 / 3) - A / 3
    N = (fmax ** (1 / 3) - fmin ** (1 / 3) + A / 3) * 3 / A
    x = np.arange(int(N)) + 1
    f = (A / 3 * x + C) ** 3
    P = 1 / f / 86400
    return np.sort(P[(P >= Pmin) & (P <= Pmax)])


def bls_search(lc, rho_sol=1.0, durations=None, window=1.0, Pmin=0.5, os_=3, n_peaks=4):
    from wotan import flatten
    from astropy.timeseries import BoxLeastSquares
    t0 = time.time()
    c = clean(lc)
    t, f, q = c
    fl = np.empty_like(f)
    for qq in np.unique(q):
        s = q == qq
        fl[s] = flatten(t[s], f[s], method="biweight", window_length=window, return_trend=False)
    g = np.isfinite(fl)
    t, fl = t[g], fl[g]
    T = t.max() - t.min()
    durations = durations if durations is not None else np.geomspace(1.2 / 24, 16 / 24, 8)
    from .search import period_range_for_duration
    Pall = ofir_periods(T, Pmin, T / 2, rho_sol, os_)
    sd = 1.4826 * np.median(np.abs(np.diff(fl))) / np.sqrt(2)
    bls = BoxLeastSquares(t, fl, dy=np.full(t.size, sd))
    rows = []
    nper = 0
    for D in durations:
        lo, hi = period_range_for_duration(D, rho_sol, Pmin, T / 2)
        P = Pall[(Pall >= max(lo, 1.01 * D)) & (Pall <= hi)]
        if P.size == 0:
            continue
        nper += P.size
        r = bls.power(P, D, objective="snr")
        rows.append(np.column_stack([r.power, P, np.full(P.size, D), r.transit_time, r.depth_snr]))
    R = np.vstack(rows)
    t1 = time.time()
    pw = R[:, 0]
    sde = (pw - np.median(pw)) / np.std(pw)
    out = []
    for i in np.argsort(pw)[::-1][:20000]:
        P_, D_, tt = R[i, 1], R[i, 2], R[i, 3]
        if any(abs(1 / P_ - 1 / o["P"]) < 2 / T for o in out):
            continue
        st = bls.compute_stats(P_, D_, tt)
        ntr = int(np.sum(st["per_transit_count"] > 0))
        out.append(dict(P=float(P_), t0=float(tt), D=float(D_), snr=float(R[i, 4]), power=float(pw[i]),
                        sde=float(sde[i]), n=ntr))
        if len(out) >= n_peaks:
            break
    return out, {"t_total": time.time() - t0, "t_bls": t1 - t0, "nper": nper}
