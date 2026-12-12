r"""Single-event statistics by *joint* local detrending and box matched filtering.

For a trial transit centred on grid cadence c with duration D (n_b cadences) we
fit, by weighted least squares inside a window |i-c| <= H,

    f_i = a_0 + a_1 x_i + a_2 x_i^2 - \delta\, b_i ,   x_i = (i-c)/H ,  b_i = 1[i in box]

The depth estimate \hat\delta and its formal variance (A^{-1})_{\delta\delta}
(A = X^T W X) are the generalised-least-squares solution.  Because the trend
and the transit are fitted *simultaneously*, the depth is unbiased by the
detrending (a separately detrended light curve suppresses transit depth by an
amount that grows with D / window; see docs/derivations.md, Sec. 2).  This is
the main reason the statistic retains sensitivity to long-duration shallow
transits.

Red noise: the formal variance assumes white noise with the per-quarter
point-to-point level.  We rescale it with an empirical factor kappa^2, the
robust variance of z = \hat\delta / \sigma_\delta measured in ~4-day chunks of
the same quarter.  This is the analogue of the Kepler TPS whitening: it
measures the actual scatter of the matched-filter output at the timescale D.
"""
from __future__ import annotations
import numpy as np
import numba as nb


@nb.njit(cache=True)
def _solve_sym(A, b, n):
    # Gaussian elimination with partial pivoting on small dense system; returns x and inv diag of last var
    M = np.zeros((n, n + n))
    for i in range(n):
        for j in range(n):
            M[i, j] = A[i, j]
        M[i, n + i] = 1.0
    for col in range(n):
        piv = col
        best = abs(M[col, col])
        for r in range(col + 1, n):
            if abs(M[r, col]) > best:
                best = abs(M[r, col]); piv = r
        if best < 1e-300:
            return False, np.zeros(n), np.zeros((n, n))
        if piv != col:
            for j in range(2 * n):
                tmp = M[col, j]; M[col, j] = M[piv, j]; M[piv, j] = tmp
        d = M[col, col]
        for j in range(2 * n):
            M[col, j] /= d
        for r in range(n):
            if r != col:
                fct = M[r, col]
                if fct != 0.0:
                    for j in range(2 * n):
                        M[r, j] -= fct * M[col, j]
    inv = M[:, n:]
    x = np.zeros(n)
    for i in range(n):
        s = 0.0
        for j in range(n):
            s += inv[i, j] * b[j]
        x[i] = s
    return True, x, inv


@nb.njit(parallel=True, cache=True)
def local_box_fit(f, w, nbox, H, step, order, min_side, q=0.0, guard=0.0):
    """Return (delta, var) on the decimated grid c = j*step.

    Template: trapezoid of total duration nbox cadences centred at
    c - nbox//2 + (nbox-1)/2, flat bottom fraction (1-q), unit depth (q=0: box).
    Points in a guard band of width `guard` cadences just outside the transit are
    excluded from the fit, so un-modelled transit wings cannot bias the baseline."""
    n = f.size
    L = (n + step - 1) // step
    delta = np.zeros(L)
    var = np.zeros(L)
    npar = order + 2
    half = nbox // 2
    hd = nbox / 2.0
    for j in nb.prange(L):
        c = j * step
        cc = c - half + (nbox - 1) / 2.0
        lo = max(0, c - H)
        hi = min(n, c + H + 1)
        nin = 0
        nl = 0
        nr = 0
        for i in range(lo, hi):
            if w[i] > 0:
                u = abs(i - cc)
                if u < hd:
                    nin += 1
                elif u >= hd + guard:
                    if i < cc:
                        nl += 1
                    else:
                        nr += 1
        if nin * 2 < nbox or nl < min_side or nr < min_side:
            continue
        A = np.zeros((npar, npar))
        rhs = np.zeros(npar)
        xs = np.zeros(npar)
        for i in range(lo, hi):
            wi = w[i]
            if wi <= 0:
                continue
            u = abs(i - cc)
            if u >= hd and u < hd + guard:
                continue
            x = (i - c) / H
            p = 1.0
            for k in range(order + 1):
                xs[k] = p
                p *= x
            if u < hd:
                if q > 0:
                    tv = (hd - u) / (q * hd)
                    if tv > 1.0:
                        tv = 1.0
                else:
                    tv = 1.0
                xs[order + 1] = -tv
            else:
                xs[order + 1] = 0.0
            fi = f[i]
            for a in range(npar):
                va = wi * xs[a]
                rhs[a] += va * fi
                for b in range(a, npar):
                    A[a, b] += va * xs[b]
        for a in range(npar):
            for b in range(a):
                A[a, b] = A[b, a]
        ok, sol, inv = _solve_sym(A, rhs, npar)
        if not ok:
            continue
        v = inv[npar - 1, npar - 1]
        if v <= 0:
            continue
        delta[j] = sol[npar - 1]
        var[j] = v
    return delta, var


def empirical_scale(delta, var, qgrid, step, chunk_len, floor=0.7):
    """kappa per decimated sample: robust std of z=delta/sigma in chunks within each quarter."""
    L = delta.size
    kappa = np.full(L, np.nan)
    good = var > 0
    z = np.zeros(L)
    z[good] = delta[good] / np.sqrt(var[good])
    qd = qgrid[::step][:L]
    for qq in np.unique(qd[good]):
        idx = np.nonzero((qd == qq) & good)[0]
        if idx.size < 10:
            continue
        nchunk = max(1, int(round(idx.size / chunk_len)))
        for part in np.array_split(idx, nchunk):
            zz = z[part]
            med = np.median(zz)
            s = 1.4826 * np.median(np.abs(zz - med))
            for _ in range(3):  # iterative clipping: strong transits must not inflate their own noise
                keep = np.abs(zz - med) < 4 * s
                if keep.sum() < 10:
                    break
                med = np.median(zz[keep])
                s = 1.4826 * np.median(np.abs(zz[keep] - med))
            kappa[part] = max(s, floor)
    kappa[~good] = np.nan
    return kappa


def _ses_one(grid, D, H_days, order, step, chunk_days, min_side, q=0.0, guard_frac=0.0):
    dt = grid["dt"]
    nbox = max(1, int(round(D / dt)))
    H = int(np.ceil(H_days / dt))
    delta, var = local_box_fit(grid["f"], grid["w"], nbox, H, step, order, min_side, q, guard_frac * nbox)
    chunk_len = max(10, int(chunk_days / (step * dt)))
    kappa = empirical_scale(delta, var, grid["q"], step, chunk_len)
    s2 = var * kappa**2
    return delta, s2, nbox


def _ses_whiten(grid, D, step, chunk_days, q, kind="W"):
    from .whiten import build_whiteners, build_psd_whiteners, whitened_ses
    key = "_wh" + kind
    if key not in grid:
        grid[key] = build_whiteners(grid) if kind == "W" else build_psd_whiteners(grid)
    dt = grid["dt"]
    nbox = max(1, int(round(D / dt)))
    d, v = whitened_ses(grid, grid[key], nbox, q)
    delta, var = d[::step].copy(), v[::step].copy()
    chunk_len = max(10, int(chunk_days / (step * dt)))
    kappa = empirical_scale(delta, var, grid["q"], step, chunk_len)
    return delta, var * kappa**2


def compute_ses(grid, D, H_days=None, order=2, chunk_days=10.0, min_side=None, step=None, adaptive=True, q=0.0, guard_frac=0.0, mode="whiten"):
    """Matched-filter outputs for duration D (days).

    Adaptive window: the trend window half-width is chosen *per quarter* among
    H in {0.6D+0.15d, 1.5D+0.5d, 2.5D+1.0d} (or the single H_days given) as the one minimising
    the median effective depth error sigma_eff.  Short windows follow fast stellar
    variability, long windows average down white noise; sigma_eff (which includes
    the empirical red-noise factor) measures exactly this trade-off, so choosing its
    minimum maximises the expected SNR of a transit of fixed depth.
    Returns dict: step, tau, tc (centre times), N=delta/s2, Dw=1/s2, delta, sig (effective)."""
    dt = grid["dt"]
    nbox = max(1, int(round(D / dt)))
    if step is None:
        step = max(1, int(np.floor(D / (4 * dt))))
    if min_side is None:
        min_side = max(3, nbox // 2)
    if H_days is not None and not adaptive:
        opts = [H_days]
    else:
        opts = [0.6 * D + 0.15, 1.5 * D + 0.5, 2.5 * D + 1.0]
    if mode == "whiten":
        opts = ["W"]
    elif mode == "psd":
        opts = ["F"]
    elif mode == "hybrid":
        opts = ["W"] + opts
    elif mode == "hybrid2":
        opts = ["F", "W"] + opts
    best_delta = best_s2 = None
    choice = None
    qd = None
    for io, Hd in enumerate(opts):
        if Hd in ("W", "F"):
            delta, s2 = _ses_whiten(grid, D, step, chunk_days, q, Hd)
        else:
            delta, s2, _ = _ses_one(grid, D, Hd, order, step, chunk_days, min_side, q, guard_frac)
        if best_delta is None:
            best_delta, best_s2 = delta, s2
            qd = grid["q"][::step][: delta.size]
            choice = np.zeros(delta.size, np.int8)
            continue
        for qq in np.unique(qd):
            sel = qd == qq
            a = best_s2[sel]; b = s2[sel]
            ga = np.isfinite(a) & (a > 0); gb = np.isfinite(b) & (b > 0)
            if gb.sum() < 10:
                continue
            ma = np.median(np.sqrt(a[ga])) if ga.sum() >= 10 else np.inf
            # require comparable coverage before switching
            if np.median(np.sqrt(b[gb])) < ma and gb.sum() >= 0.9 * ga.sum():
                best_delta[sel] = delta[sel]; best_s2[sel] = s2[sel]; choice[sel] = io
    delta, s2 = best_delta, best_s2
    L = delta.size
    good = np.isfinite(s2) & (s2 > 0)
    N = np.zeros(L); Dw = np.zeros(L); sig = np.full(L, np.inf)
    N[good] = delta[good] / s2[good]
    Dw[good] = 1.0 / s2[good]
    sig[good] = np.sqrt(s2[good])
    half = nbox // 2
    tc = grid["t"][0] + (np.arange(L) * step - half + (nbox - 1) / 2.0) * dt
    return {"D": D, "nbox": nbox, "step": step, "tau": step * dt, "tc": tc, "N": N, "Dw": Dw,
            "delta": delta, "sig": sig, "choice": choice}
