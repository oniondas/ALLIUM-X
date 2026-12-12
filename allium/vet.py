"""Stage 2: diagnostic features for each threshold-crossing candidate.

All features are computed from the light curve alone (no pixel data, no catalogue
priors except stellar density) so that the same vetter applies to injected,
negative-control and real searches.  Raw period and depth are deliberately NOT
used as classifier features, so the vetter cannot learn the injection prior.
"""
from __future__ import annotations
import numpy as np
from .preprocess import clean, to_grid
from .ses import compute_ses
from .search import evaluate, D0_SUN_1YR

FEATURES = [
    "cr", "rcr", "mes", "n", "chi2r", "cr_over_mes", "frac_max_ses2", "loo_min", "frac_pos",
    "oddeven_sig", "sec_ratio", "neg_ratio", "phase_z", "phase_std", "edge_frac",
    "dur_ratio_log", "mes_half_ratio", "mes_double_ratio", "kappa_tr", "cr_gap", "depth_snr_med",
    "season_spread",
]


def _phase_curve(s, P, t0, D, nu0=4.0):
    """MES as a function of epoch offset across the full orbit (step D/4)."""
    tau = s["tau"]
    tc0 = s["tc"][0]
    L = s["N"].size
    step = max(tau, D / 4)
    offs = np.arange(0, P, step)
    kmin = int(np.floor((tc0 - t0) / P)) - 1
    kmax = int(np.ceil((s["tc"][-1] - t0) / P)) + 1
    k = np.arange(kmin, kmax + 1)
    T = t0 + offs[:, None] + k[None, :] * P
    pos = np.rint((T - tc0) / tau).astype(np.int64)
    ok = (pos >= 0) & (pos < L)
    pos = np.where(ok, pos, 0)
    Nn = np.where(ok, s["N"][pos], 0.0)
    Dd = np.where(ok, s["Dw"][pos], 0.0)
    sd = Dd.sum(1)
    mes = np.where(sd > 0, Nn.sum(1) / np.sqrt(np.where(sd > 0, sd, 1)), 0.0)
    return offs, mes


def features(grid, c, rho_sol=1.0, other_crs=(), cache=None):
    cache = {} if cache is None else cache
    P, t0, D = c["P"], c["t0"], c["D"]
    key = round(D, 6)
    if key not in cache:
        cache[key] = compute_ses(grid, D, step=1)
    s = cache[key]
    e = evaluate(s, P, t0)
    f = {}
    n = e["n"]
    f["cr"], f["mes"], f["n"], f["rcr"] = e["cr"], e["mes"], n, e["rcr"]
    f["chi2r"] = e["chi2"] / max(1, n - 1)
    f["cr_over_mes"] = e["cr"] / e["mes"] if e["mes"] > 0 else 0
    sk = e["ses_k"]
    if n == 0 or e["mes"] <= 0:
        return None
    s2 = (sk**2).sum()
    f["frac_max_ses2"] = (sk.max() ** 2) / s2 if s2 > 0 else 1
    N = sk / e["sig_k"]  # N_k
    Dk = 1 / e["sig_k"] ** 2
    Ns, Ds = N.sum(), Dk.sum()
    loo = [(Ns - N[i]) / np.sqrt(Ds - Dk[i]) for i in range(n) if Ds - Dk[i] > 0]
    f["loo_min"] = min(loo) / e["mes"] if loo else 0
    f["frac_pos"] = (sk > 0).mean()
    odd = (e["k"] % 2) == 1
    if odd.sum() >= 1 and (~odd).sum() >= 1:
        d1 = N[odd].sum() / Dk[odd].sum(); e1 = 1 / np.sqrt(Dk[odd].sum())
        d2 = N[~odd].sum() / Dk[~odd].sum(); e2 = 1 / np.sqrt(Dk[~odd].sum())
        f["oddeven_sig"] = abs(d1 - d2) / np.hypot(e1, e2)
    else:
        f["oddeven_sig"] = 0.0
    offs, pm = _phase_curve(s, P, t0, D)
    away = (offs > D) & (offs < P - D)
    if away.sum() >= 3:
        pa = pm[away]
        med = np.median(pa)
        sd = 1.4826 * np.median(np.abs(pa - med))
        f["sec_ratio"] = pa.max() / e["mes"]
        f["neg_ratio"] = -pa.min() / e["mes"]
        f["phase_std"] = sd
        f["phase_z"] = (e["mes"] - med) / max(sd, 0.3)
    else:
        f["sec_ratio"] = f["neg_ratio"] = 0.0
        f["phase_std"] = 1.0
        f["phase_z"] = e["mes"]
    # transits near data gaps (>0.5 d) or quarter edges
    t = grid["t"]
    valid = grid["w"] > 0
    tv = t[valid]
    gaps = np.nonzero(np.diff(tv) > 0.5)[0]
    edges = np.concatenate([[tv[0]], tv[gaps], tv[gaps + 1], [tv[-1]]])
    tt = t0 + e["k"] * P
    dmin = np.min(np.abs(tt[:, None] - edges[None, :]), axis=1)
    f["edge_frac"] = float((dmin < max(1.0, 2 * D)).mean())
    Dc = D0_SUN_1YR * (P / 365.25) ** (1 / 3) * rho_sol ** (-1 / 3)
    f["dur_ratio_log"] = np.log(D / Dc)
    for nm, fac in (("mes_half_ratio", 0.5), ("mes_double_ratio", 2.0)):
        D2 = D * fac
        k2 = round(D2, 6)
        if k2 not in cache:
            cache[k2] = compute_ses(grid, D2, step=1)
        e2 = evaluate(cache[k2], P, t0)
        f[nm] = e2["mes"] / e["mes"]
    # local noise around transits relative to global (kappa-scaled sigma)
    sig = s["sig"]
    g = np.isfinite(sig)
    f["kappa_tr"] = float(np.median(e["sig_k"]) / np.median(sig[g])) if g.any() else 1.0
    f["cr_gap"] = e["cr"] - max(other_crs) if len(other_crs) else e["cr"] - 6.0
    f["depth_snr_med"] = float(np.median(sk)) * np.sqrt(n) / e["mes"]
    # spread of transits across Kepler seasons (systematics are season-dependent)
    q = grid["q"][np.clip(np.rint((tt - t[0]) / grid["dt"]).astype(int), 0, t.size - 1)]
    seasons = q[q >= 0] % 4
    f["season_spread"] = len(np.unique(seasons)) / 4.0
    f["depth"] = e["depth"]
    f["depth_err"] = e["depth_err"]
    return f
