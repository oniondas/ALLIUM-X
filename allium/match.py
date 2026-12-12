"""Ephemeris matching between a detected candidate and a known (injected) signal."""
from __future__ import annotations
import numpy as np


def epoch_offset(t0, ti, P):
    return abs(((t0 - ti + 0.5 * P) % P) - 0.5 * P)


def match(c, inj_P, inj_t0, inj_D, ptol=0.01, allow_alias=False):
    """Return 'exact', 'alias' or None.
    exact: |P/Pi - 1| < ptol and transit centres coincide within half the (longer) duration.
    alias: P/Pi in {1/2, 2, 1/3, 3} (within ptol) and the epochs coincide modulo the shorter period."""
    P, t0 = c["P"], c["t0"]
    tol = 0.5 * max(inj_D, c["D"])
    if abs(P / inj_P - 1) < ptol and epoch_offset(t0, inj_t0, inj_P) < tol:
        return "exact"
    if allow_alias:
        for r in (0.5, 2.0, 1 / 3, 3.0):
            if abs(P / (inj_P * r) - 1) < ptol and epoch_offset(t0, inj_t0, min(P, inj_P)) < tol:
                return "alias"
    return None
