"""Negative-control light curves (after Kepler DR25, Coughlin 2017; Christiansen 2020).

* inverted:  flux -> 2 median - flux per quarter.  Transits/eclipses become brightenings,
             while symmetric systematics and noise survive; any periodic dip found is false.
* scrambled: year-long blocks of quarters (Q1-4, Q5-8, Q9-12, Q13-16) are permuted while each
             quarter keeps its season (same CCD position), destroying astrophysical periodicity but
             preserving the instrumental systematics of each season.
"""
from __future__ import annotations
import numpy as np

YEAR_PERMS = {"scr1": [2, 0, 3, 1], "scr2": [3, 2, 1, 0], "scr3": [1, 3, 0, 2]}


def invert(lc: dict) -> dict:
    out = dict(lc)
    f = lc["flux"].astype(float).copy()
    q = lc["quarter"]
    for qq in np.unique(q):
        s = q == qq
        med = np.nanmedian(f[s])
        f[s] = 2 * med - f[s]
    out["flux"] = f
    return out


def scramble(lc: dict, perm=(2, 0, 3, 1)) -> dict:
    t, q = lc["time"], lc["quarter"].astype(int)
    starts = {}
    for qq in np.unique(q):
        tt = t[(q == qq) & np.isfinite(t)]
        if tt.size:
            starts[qq] = tt.min()
    tn = np.full_like(t, np.nan)
    qn = q.copy()
    for qq, st in starts.items():
        if qq < 1 or qq > 16:
            continue  # Q0 and Q17 are dropped (no partner slot)
        y, season = (qq - 1) // 4, (qq - 1) % 4
        tq = 4 * perm[y] + season + 1
        if tq not in starts:
            continue
        s = q == qq
        tn[s] = t[s] - st + starts[tq]
        qn[s] = tq
    keep = np.isfinite(tn)
    out = {k: v[keep] for k, v in lc.items()}
    out["time"] = tn[keep]
    out["quarter"] = qn[keep].astype(lc["quarter"].dtype)
    o = np.argsort(out["time"], kind="stable")
    return {k: v[o] for k, v in out.items()}
