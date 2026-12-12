"""ALLIUM-X periodic transit search (stage 1: detection).

Per star:
  clean -> uniform grid -> for each trial duration: joint local-fit SES with
  adaptive trend window (ses.py) -> stellar-density-aware period range ->
  fold with CR-MES (FFA for short periods, exact anchored folding for long
  periods; fold.py) -> merge periodograms -> distinct peaks -> full-resolution
  refinement (finer duration/period/epoch) -> de-duplicate by in-transit overlap
  -> list of candidates (threshold-crossing events) ranked by CR-MES.
"""
from __future__ import annotations
import time
import numpy as np
from scipy.ndimage import maximum_filter1d
from .preprocess import clean, to_grid
from .ses import compute_ses
from .fold import ffa_search, anchor_search, period_grid

D0_SUN_1YR = 13.0 / 24  # days: central transit duration, P=365.25 d, solar density


def default_durations(n=9, lo=1.2 / 24, hi=24.0 / 24):
    return np.geomspace(lo, hi, n)


def period_range_for_duration(D, rho_sol, Pmin, Pmax, fac_rho=3.0, fac_long=1.3, fac_short=0.35):
    """Periods for which duration D is plausible: circular orbit, b <~ 0.94,
    stellar density within a factor fac_rho of the catalogue value."""
    rlo, rhi = rho_sol / fac_rho, rho_sol * fac_rho
    p_lo = 365.25 * (D / (fac_long * D0_SUN_1YR)) ** 3 * rlo
    p_hi = 365.25 * (D / (fac_short * D0_SUN_1YR)) ** 3 * rhi
    return max(Pmin, p_lo), min(Pmax, p_hi)


class Config:
    def __init__(self, **kw):
        self.durations = default_durations()
        self.Pmin = 0.5
        self.Pmax = None  # default: baseline / 2
        self.min_transits = 3
        self.nu0 = 4.0
        self.fscat = 0.15
        self.alpha = 0.33
        self.order = 2
        self.adaptive = True
        self.n_peaks = 15
        self.max_cands = 4
        self.max_passes = 3
        self.remove_cr = 9.0
        self.remove_pmax = 10.0  # re-search only after removing short-period (variability/EB) signals
        self.fac_rho = 3.0
        self.mfloor = 6.5
        self.split_nmax = 12
        self.prewhiten = True  # sinusoid prewhitening after the first short-period removal
        for k, v in kw.items():
            if not hasattr(self, k):
                raise KeyError(k)
            setattr(self, k, v)


def evaluate(ses, P, t0, nu0=4.0, fscat=0.15):
    """Exact statistics of a (P, t0) ephemeris on an SES set (any decimation)."""
    tc0, tau, L = ses["tc"][0], ses["tau"], ses["N"].size
    kmin = int(np.ceil((tc0 - t0) / P - 0.5))
    kmax = int(np.floor((ses["tc"][-1] - t0) / P + 0.5))
    k = np.arange(kmin, kmax + 1)
    pos = np.rint((t0 + k * P - tc0) / tau).astype(np.int64)
    ok = (pos >= 0) & (pos < L)
    k, pos = k[ok], pos[ok]
    Dw = ses["Dw"][pos]
    g = Dw > 0
    k, pos, Dw = k[g], pos[g], Dw[g]
    N = ses["N"][pos]
    n = k.size
    if n == 0:
        return dict(mes=0.0, cr=0.0, rcr=0.0, n=0, chi2=0.0, k=k, ses_k=np.zeros(0), depth_k=np.zeros(0),
                    sig_k=np.zeros(0), depth=0.0, depth_err=np.inf)
    mes = N.sum() / np.sqrt(Dw.sum())
    sesk = N / np.sqrt(Dw)
    chi2 = float((sesk**2).sum() - mes**2)
    r2 = (chi2 / (1 + fscat**2 * mes**2 / n) + nu0) / (n - 1 + nu0) if n > 1 else 1.0
    cr = mes / np.sqrt(r2) if r2 > 1 else mes
    rcr = cr
    if n >= 2:  # robust CR: leave out the strongest single event (see fold.anchor_search)
        i = int(np.argmax(sesk))
        dl = Dw.sum() - Dw[i]
        if dl > 0:
            rcr = min(cr, (N.sum() - N[i]) / np.sqrt(dl) * np.sqrt(n / (n - 1.0)))
    return dict(mes=float(mes), cr=float(cr), rcr=float(rcr), n=int(n), chi2=chi2, k=k, ses_k=sesk,
                depth_k=N / Dw, sig_k=1 / np.sqrt(Dw), depth=float(N.sum() / Dw.sum()),
                depth_err=float(1 / np.sqrt(Dw.sum())))


def periodogram(grid, cfg, rho_sol, T, Pmax, timings):
    rows = []  # (cr, P, m, j, mes, n, chi2)
    sess = []
    for m, D in enumerate(cfg.durations):
        t1 = time.time()
        s = compute_ses(grid, D, order=cfg.order, adaptive=cfg.adaptive)
        sess.append(s)
        timings["ses"] += time.time() - t1
        p_lo, p_hi = period_range_for_duration(D, rho_sol, cfg.Pmin, Pmax, fac_rho=cfg.fac_rho)
        if p_hi <= p_lo:
            continue
        t1 = time.time()
        Dw = s["Dw"]
        pos = Dw > 0
        S2 = np.where(pos, s["N"] ** 2 / np.where(pos, Dw, 1.0), 0.0)
        C = pos.astype(np.float64)
        tau = s["tau"]
        ses_v = np.where(pos, s["N"] / np.sqrt(np.where(pos, Dw, 1.0)), -np.inf)
        P_split = min(max(p_lo, T / cfg.split_nmax), p_hi)
        if P_split > p_lo:  # short periods: fast folding algorithm
            pmin = max(2, int(np.floor(p_lo / tau)))
            pmax = int(np.ceil(P_split / tau))
            per, cr, mes, j, n, chi2 = ffa_search(s["N"], Dw, S2, C, pmin, pmax, cfg.nu0, cfg.min_transits, cfg.fscat)
            keep = cr > 0
            rows.append(np.column_stack([cr[keep], per[keep] * tau, np.full(keep.sum(), m), j[keep],
                                         mes[keep], n[keep], chi2[keep]]))
            timings["nper"] += per.size
        if p_hi > P_split:  # long periods: anchored folding
            P = period_grid(P_split, p_hi, D, T, cfg.alpha)
            if P.size:
                nmax = np.floor(T / P) + 1.0
                thr_min = cfg.mfloor / np.sqrt(nmax.max())
                hw = max(1, s["nbox"] // (2 * s["step"]))
                lmax = ses_v >= maximum_filter1d(ses_v, 2 * hw + 1, mode="nearest")
                anc = np.nonzero(lmax & (ses_v >= thr_min))[0]
                anc = anc[np.argsort(-ses_v[anc])]
                cr, mes, j, n, chi2 = anchor_search(s["N"], Dw, S2, C, ses_v, anc, tau, P, nmax,
                                                    cfg.mfloor, cfg.nu0, cfg.min_transits, cfg.fscat)
                keep = cr > 0
                rows.append(np.column_stack([cr[keep], P[keep], np.full(keep.sum(), m), j[keep],
                                             mes[keep], n[keep], chi2[keep]]))
                timings["nper"] += P.size
        timings["fold"] += time.time() - t1
    if not rows:
        return None, sess
    return np.vstack(rows), sess


def pick_peaks(R, n_peaks, T, durations=None):
    """Distinct peaks by CR.  Two rows are the same peak when their periods are closer than the
    width of a transit-search peak, |d ln P| < 3 D / T (phase drift < 3 durations over the
    baseline), capped at 2/T in frequency.  (A fixed 2/T frequency window, used in v1-v3,
    spans tens of percent in period at P > 100 d and hid real long-period signals behind
    unrelated stronger peaks.)"""
    o = np.argsort(R[:, 0])[::-1][: 20000]
    chosen = []
    for i in o:
        P = R[i, 1]
        D = durations[int(R[i, 2])] if durations is not None else 0.0
        dup = False
        for c in chosen:
            Pc = R[c, 1]
            Dm = max(D, durations[int(R[c, 2])]) if durations is not None else 0.0
            tol = min(2.0 / T, 3.0 * Dm / (T * max(P, Pc))) if durations is not None else 2.0 / T
            if abs(1 / P - 1 / Pc) < tol:
                dup = True
                break
        if dup:
            continue
        chosen.append(i)
        if len(chosen) >= n_peaks:
            break
    return R[chosen]


def full_res_ses(grid, D, cfg):
    return compute_ses(grid, D, order=cfg.order, adaptive=cfg.adaptive, step=1)


def refine(grid, cfg, sess, row, T, cache):
    """Full-resolution refinement around a coarse peak over a finer duration ladder."""
    P0, m0, j0 = row[1], int(row[2]), int(row[3])
    t00 = sess[m0]["tc"][j0]
    durs = cfg.durations
    r = durs[1] / durs[0] if len(durs) > 1 else 1.3
    ladder = [durs[m0] * r ** x for x in (-0.5, 0.0, 0.5)]
    best = None
    span = sess[m0]["tau"] + grid["dt"]
    for D in ladder:
        key = round(D, 6)
        if key not in cache:
            cache[key] = full_res_ses(grid, D, cfg)
        s = cache[key]
        dP = cfg.alpha * D / T * P0
        for P in P0 + dP * np.linspace(-1.5, 1.5, 9):
            for t0 in t00 + np.arange(-span, span + 1e-9, grid["dt"]):
                e = evaluate(s, P, t0, cfg.nu0, cfg.fscat)
                if e["n"] >= cfg.min_transits and (best is None or e["cr"] > best["cr"]):
                    e.update(P=float(P), t0=float(t0), D=float(D))
                    best = e
    if best is not None:  # second pass: finer period around best
        s = cache[round(best["D"], 6)]
        dP = cfg.alpha * best["D"] / T * best["P"] / 4
        b2 = best
        for P in best["P"] + dP * np.linspace(-1, 1, 9):
            for t0 in best["t0"] + np.arange(-2, 3) * grid["dt"] / 2:
                e = evaluate(s, P, t0, cfg.nu0, cfg.fscat)
                if e["n"] >= cfg.min_transits and e["cr"] > b2["cr"]:
                    e.update(P=float(P), t0=float(t0), D=best["D"])
                    b2 = e
        best = b2
    return best


def overlap_frac(a, b, T):
    """Fraction of a's in-transit time that is also in-transit for b (sampled on a grid)."""
    t = np.arange(0, T, 0.01) + min(a["t0"], b["t0"]) - a["P"]
    ia = np.abs(((t - a["t0"] + 0.5 * a["P"]) % a["P"]) - 0.5 * a["P"]) < 0.5 * a["D"]
    ib = np.abs(((t - b["t0"] + 0.5 * b["P"]) % b["P"]) - 0.5 * b["P"]) < 0.5 * b["D"]
    return (ia & ib).sum() / max(1, ia.sum())


def harmonic_check(e, s, cfg):
    """Adopt P/2 or P/3 if it has higher CR-MES (catches double/triple-period detections when the
    intermediate transits are present but individually weak or partly in gaps)."""
    best = e
    for k in (2, 3):
        e2 = evaluate(s, e["P"] / k, e["t0"], cfg.nu0, cfg.fscat)
        if e2["n"] >= cfg.min_transits and e2["mes"] > best["mes"] and e2["cr"] > 0.5 * best["cr"]:
            e2.update(P=e["P"] / k, t0=e["t0"], D=e["D"])
            best = e2
    return best


def remove_signal(grid, sig):
    """Remove a dominant periodic signal before re-searching.
    P <= 10 d: subtract its phase-folded, binned profile (removes pulsations / EBs /
    ellipsoidal or spot-coherent signals of any shape, barely affecting transits at other
    periods).  P > 10 d: mask its transits (+-1 duration)."""
    P, t0, D = sig["P"], sig["t0"], sig["D"]
    t, f, w = grid["t"], grid["f"], grid["w"]
    valid = w > 0
    if P <= 10:
        # quasi-periodic tracking: binned folded profile per chunk of ~8 cycles (spots evolve)
        from scipy.ndimage import median_filter
        dt = grid["dt"]
        idx = np.arange(t.size)
        fi = f.copy()
        fi[~valid] = np.interp(idx[~valid], idx[valid], f[valid])
        win = int(max(3 * P, 2.0) / dt) | 1
        base = median_filter(fi, size=win, mode="nearest")
        r = f - base
        nb = int(np.clip(P / (1.5 * grid["dt"]), 16, 480))
        ph = (((t - t0) / P) % 1.0 * nb).astype(np.int64) % nb
        chunk = max(16 * P, 4.0)
        cid = ((t - t[0]) / chunk).astype(np.int64)
        corr = np.zeros(t.size)
        for cc in np.unique(cid[valid]):
            mc = valid & (cid == cc)
            prof = np.zeros(nb)
            cnt = np.bincount(ph[mc], minlength=nb)
            if (cnt >= 2).sum() < 0.8 * nb:
                continue
            for b in range(nb):
                m = mc & (ph == b)
                if m.sum() >= 2:
                    prof[b] = np.median(r[m])
            corr[mc] = prof[ph[mc]]
        f[valid] = f[valid] - corr[valid]
        if sig.get("prewhiten"):
            from .prewhiten import prewhiten_grid
            prewhiten_grid(grid)
    else:
        phd = np.abs(((t - t0 + 0.5 * P) % P) - 0.5 * P)
        w[phd < D] = 0.0
    for k in [k for k in grid if k.startswith("_wh")]:
        del grid[k]


def apply_removals(grid, removed):
    for sig in removed:
        remove_signal(grid, sig)


def _related(P1, P2, tol=0.01):
    r = P1 / P2
    for a in range(1, 5):
        for b in range(1, 5):
            if abs(r * b / a - 1) < tol:
                return True
    return False


def _dedup_add(out, e, T):
    for i, o in enumerate(out):
        # true aliases share >= half the transits of one of the pair; a 3-event noise peak that
        # shares a single event with a real signal (overlap 1/3) must not swallow it
        if _related(e["P"], o["P"]) and max(overlap_frac(e, o, T), overlap_frac(o, e, T)) > 0.55:
            if e["mes"] > o["mes"] and e["cr"] > 0.8 * o["cr"] and not o.get("removed"):
                out[i] = e
            return False
    out.append(e)
    return True


def search_star(lc, rho_sol=1.0, cfg: Config | None = None, return_grid=False):
    cfg = cfg or Config()
    timings = {"ses": 0.0, "fold": 0.0, "refine": 0.0, "nper": 0}
    c = clean(lc)
    if c is None:
        return ([], None) if return_grid else []
    grid = to_grid(*c)
    T = grid["t"][-1] - grid["t"][0]
    Pmax = cfg.Pmax or T / 2.0
    out = []
    removed = []
    for it in range(cfg.max_passes):
        R, sess = periodogram(grid, cfg, rho_sol, T, Pmax, timings)
        if R is None:
            break
        peaks = pick_peaks(R, cfg.n_peaks, T, cfg.durations)
        t1 = time.time()
        cache = {}
        cands = []
        for row in peaks:
            if row[0] < cfg.mfloor * 0.85:
                continue
            e = refine(grid, cfg, sess, row, T, cache)
            if e is not None:
                e = harmonic_check(e, cache[round(e["D"], 6)], cfg)
                e["coarse_cr"] = float(row[0])
                e["pass"] = it
                e["removed_before"] = [dict(x) for x in removed]
                cands.append(e)
        timings["refine"] += time.time() - t1
        cands.sort(key=lambda e: -e["cr"])
        if not cands:
            break
        pass_list = []
        for e in cands:
            _dedup_add(pass_list, e, T)
        pass_list.sort(key=lambda e: -e["cr"])
        top = pass_list[0]
        # earlier-pass candidates may be aliases of the removed signal: keep removed signals + this pass
        out = [o for o in out if o.get("removed")] + pass_list
        if top["cr"] >= cfg.remove_cr and top["P"] <= cfg.remove_pmax and it < cfg.max_passes - 1 and not any(
                abs(top["P"] / r["P"] - 1) < 0.01 for r in removed):
            top["removed"] = True
            sig = {"P": top["P"], "t0": top["t0"], "D": top["D"]}
            if cfg.prewhiten and not removed:
                sig["prewhiten"] = True
            removed.append(sig)
            remove_signal(grid, sig)
        else:
            break
    out.sort(key=lambda e: (not e.get("removed", False), -e.get("rcr", e["cr"])))
    out = out[: cfg.max_cands + len(removed)]
    for i, e in enumerate(out):
        e["rank"] = i
        e["timings"] = timings
        e["T"] = T
    if return_grid:
        return out, grid
    return out
