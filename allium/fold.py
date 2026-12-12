r"""Period folding of single-event statistics.

For period P and phase j, the K transits fall on decimated-grid samples
j + round(k P / tau).  With N_i = delta_i / sigma_i^2, D_i = 1 / sigma_i^2,

    MES   = sum N / sqrt(sum D)              (inverse-variance weighted depth / its error)
    S2    = sum N^2 / D  = sum SES_k^2
    chi2  = S2 - MES^2                       (~ chi^2_{n-1} for a constant-depth signal)

Consistency-regularised MES (CR-MES): the depth uncertainty is inflated by a
shrunken Birge ratio

    R2    = (chi2' + nu0) / (n - 1 + nu0),   CR = MES / sqrt(max(1, R2))
    chi2' = chi2 / (1 + f^2 MES^2 / n)

where f is an allowed intrinsic fractional depth scatter between transits
(aperture/crowding changes between quarters; f = 0.15): with per-transit
variance sigma_k^2 + f^2 delta^2 and SES_k^2 ~ MES^2/n the chi2 shrinks by that
factor.  Without it, strong genuine signals would be penalised.

i.e. the error of the mean depth is taken from the larger of the formal error
and the empirical transit-to-transit scatter, with nu0 pseudo-degrees of freedom
of prior belief in the formal error.  A single outlying event (systematic,
flare-recovery, single deep dip) that would otherwise create a high MES at
every period is strongly down-weighted, while a constant-depth periodic signal
is essentially unaffected (E[R2] = 1).  See docs/derivations.md Sec. 3.
"""
from __future__ import annotations
import numpy as np
import numba as nb


@nb.njit(parallel=True, cache=True)
def fold_search(N, Dw, S2, C, tau, periods, nu0, min_transits):
    nP = periods.size
    L = N.size
    best_cr = np.zeros(nP)
    best_mes = np.zeros(nP)
    best_j = np.zeros(nP, np.int64)
    best_n = np.zeros(nP, np.int64)
    best_chi2 = np.zeros(nP)
    for p in nb.prange(nP):
        P = periods[p] / tau
        nph = int(np.ceil(P))
        if nph < 1:
            continue
        aN = np.zeros(nph)
        aD = np.zeros(nph)
        aS = np.zeros(nph)
        aC = np.zeros(nph, np.int64)
        K = int(np.ceil(L / P)) + 1
        for k in range(K):
            off = int(np.rint(k * P))
            if off >= L:
                continue
            m = min(nph, L - off)
            for j in range(m):
                aN[j] += N[off + j]
                aD[j] += Dw[off + j]
                aS[j] += S2[off + j]
                aC[j] += C[off + j]
        bc = 0.0
        for j in range(nph):
            c = aC[j]
            if c < min_transits:
                continue
            if aN[j] <= 0:
                continue
            mes = aN[j] / np.sqrt(aD[j])
            if mes <= 0:
                continue
            chi2 = aS[j] - mes * mes
            r2 = (chi2 + nu0) / (c - 1 + nu0)
            cr = mes / np.sqrt(r2) if r2 > 1.0 else mes
            if cr > bc:
                bc = cr
                best_cr[p] = cr
                best_mes[p] = mes
                best_j[p] = j
                best_n[p] = c
                best_chi2[p] = chi2
    return best_cr, best_mes, best_j, best_n, best_chi2


def period_grid(Pmin, Pmax, D, T, alpha=0.25):
    """Uniform in ln P with spacing alpha*D/T (max phase drift alpha*D across baseline)."""
    if Pmax <= Pmin:
        return np.zeros(0)
    dlnp = alpha * D / T
    n = int(np.ceil(np.log(Pmax / Pmin) / dlnp)) + 1
    return np.exp(np.linspace(np.log(Pmin), np.log(Pmax), n))


# ---------------------------------------------------------------------------
# Fast Folding Algorithm (Staelin 1969) generalised to the 4 additive sums
# (N, D, S2, count) needed for CR-MES.  For a base period of p samples the
# series is reshaped into m2 = 2^ceil(log2(m)) rows of p (zero-padded rows carry
# zero weight).  log2(m2) radix-2 shift-and-add stages yield the folded sums for
# all m2 trial periods p + s/m2, s = 0..m2-1, i.e. every period whose phase
# drift across the baseline differs by <= 1 sample, at cost O(m2 p log m2)
# instead of O(m2 * m2 p) for brute-force folding of the same period set.
# ---------------------------------------------------------------------------


@nb.njit(cache=True, fastmath=True)
def _ffa_stage(src, dst, m2, p, b):
    # src/dst: (m2*p, 4) float32, interleaved (N, D, S2, count); combine blocks of b rows -> 2b rows
    nblk = m2 // (2 * b)
    for blk in range(nblk):
        a0 = blk * 2 * b
        b0 = a0 + b
        for k in range(b):
            ra = (a0 + k) * p
            rb = (b0 + k) * p
            for par in range(2):
                sh = (k + par) % p
                ro = (a0 + 2 * k + par) * p
                for j in range(p - sh):
                    for q in range(4):
                        dst[ro + j, q] = src[ra + j, q] + src[rb + j + sh, q]
                for j in range(p - sh, p):
                    for q in range(4):
                        dst[ro + j, q] = src[ra + j, q] + src[rb + j + sh - p, q]


@nb.njit(parallel=True, cache=True)
def ffa_search(N, Dw, S2, C, pmin, pmax, nu0, min_transits, fscat):
    L = N.size
    nps = pmax - pmin + 1
    X = np.empty((L, 4), np.float32)
    for t in range(L):
        X[t, 0] = N[t]; X[t, 1] = Dw[t]; X[t, 2] = S2[t]; X[t, 3] = C[t]
    offs = np.zeros(nps + 1, np.int64)
    for i in range(nps):
        p = pmin + i
        m = (L + p - 1) // p
        m2 = 1
        while m2 < m:
            m2 *= 2
        offs[i + 1] = offs[i] + m2
    tot = offs[-1]
    o_per = np.zeros(tot)
    o_cr = np.zeros(tot, np.float32)
    o_mes = np.zeros(tot, np.float32)
    o_j = np.zeros(tot, np.int32)
    o_n = np.zeros(tot, np.int16)
    o_chi2 = np.zeros(tot, np.float32)
    for i in nb.prange(nps):
        p = pmin + i
        m2 = offs[i + 1] - offs[i]
        sz = m2 * p
        A = np.zeros((sz, 4), np.float32)
        B = np.zeros((sz, 4), np.float32)
        n_ = min(L, sz)
        A[:n_] = X[:n_]
        cur = 0
        b = 1
        while b < m2:
            if cur == 0:
                _ffa_stage(A, B, m2, p, b)
            else:
                _ffa_stage(B, A, m2, p, b)
            cur = 1 - cur
            b *= 2
        R = A if cur == 0 else B
        for s in range(m2):
            idx = offs[i] + s
            o_per[idx] = p + s / m2
            bc = 0.0
            r0 = s * p
            for j in range(p):
                c = R[r0 + j, 3]
                if c < min_transits - 0.5:
                    continue
                an = R[r0 + j, 0]
                if an <= 0:
                    continue
                mes = an / np.sqrt(R[r0 + j, 1])
                chi2 = R[r0 + j, 2] - mes * mes
                r2 = (chi2 / (1.0 + fscat * fscat * mes * mes / c) + nu0) / (c - 1 + nu0)
                cr = mes / np.sqrt(r2) if r2 > 1.0 else mes
                if cr > bc:
                    bc = cr
                    o_cr[idx] = cr
                    o_mes[idx] = mes
                    o_j[idx] = j
                    o_n[idx] = int(c + 0.5)
                    o_chi2[idx] = chi2
    return o_per, o_cr, o_mes, o_j, o_n, o_chi2


# ---------------------------------------------------------------------------
# Anchored folding for long periods.
#
# Lemma: with w_k = sqrt(D_k / sum D) (sum w_k^2 = 1, sum w_k <= sqrt(n)),
#   MES = sum_k w_k SES_k <= sqrt(n) * max_k SES_k .
# Hence any (P, phase) with MES >= M_floor contains a transit sample with
# SES >= M_floor / sqrt(n_max(P)).  For long periods n_max is small, so only a
# few per cent of samples can be "anchors"; folding only through anchors is
# *exact* for every ephemeris above the floor and costs
# O(n_anchor * n_period * n_transit) instead of O(L * n_period).
# ---------------------------------------------------------------------------


@nb.njit(parallel=True, cache=True)
def anchor_search(N, Dw, S2, C, ses, anchors, tau, periods, nmax, mfloor, nu0, min_transits, fscat):
    nP = periods.size
    L = N.size
    best_cr = np.zeros(nP)
    best_mes = np.zeros(nP)
    best_j = np.zeros(nP, np.int64)
    best_n = np.zeros(nP, np.int64)
    best_chi2 = np.zeros(nP)
    for p in nb.prange(nP):
        Pt = periods[p] / tau
        thr = mfloor / np.sqrt(nmax[p])
        bc = 0.0
        for ai in range(anchors.size):
            a = anchors[ai]
            if ses[a] < thr:
                break  # anchors sorted by decreasing SES
            # first transit index at or after 0
            kneg = int(np.floor((a + 0.5) / Pt))
            an = 0.0; ad = 0.0; as2 = 0.0; ac = 0.0
            smax = -1e30; nmx = 0.0; dmx = 0.0
            first = -1
            k = -kneg
            while True:
                pos = a + int(np.rint(k * Pt))
                if pos >= L:
                    break
                if pos >= 0:
                    if first < 0:
                        first = pos
                    an += N[pos]; ad += Dw[pos]; as2 += S2[pos]; ac += C[pos]
                    if C[pos] > 0 and ses[pos] > smax:
                        smax = ses[pos]; nmx = N[pos]; dmx = Dw[pos]
                k += 1
            if ac < min_transits or an <= 0:
                continue
            mes = an / np.sqrt(ad)
            chi2 = as2 - mes * mes
            r2 = (chi2 / (1.0 + fscat * fscat * mes * mes / ac) + nu0) / (ac - 1 + nu0)
            cr = mes / np.sqrt(r2) if r2 > 1.0 else mes
            # robust ranking: leave out the strongest event (sqrt(n/(n-1)) rescaling makes this
            # equal to MES for equal-SES events); suppresses the combinatorial forest of few-event
            # long-period peaks built around one strong single event
            if ad - dmx > 0:
                sl = (an - nmx) / np.sqrt(ad - dmx) * np.sqrt(ac / (ac - 1.0))
                if sl < cr:
                    cr = sl
            if cr > bc:
                bc = cr
                best_cr[p] = cr; best_mes[p] = mes; best_j[p] = first
                best_n[p] = int(ac); best_chi2[p] = chi2
    return best_cr, best_mes, best_j, best_n, best_chi2
