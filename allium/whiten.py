r"""Multiscale-whitened matched filter (TPS-like; Jenkins 2002, Tenenbaum et al. 2012).

Each quarter's relative flux x(t) is split into an undecimated band-pass
pyramid with Gaussian kernels G_k (sigma = 2^k cadences):

    x = sum_{k=1..K} b_k + r_K ,   b_k = G_{k-1} x - G_k x ,  G_0 = identity

Within each band the noise is modelled as locally white with a time-varying
variance sigma_k^2(t) (robust running estimate, window ~ 50 * 2^k cadences).
For a template s (unit-depth box/trapezoid, centred at t) with the same band
components s_k, the generalised matched-filter outputs are

    N(t) = sum_k sum_tau b_k(tau) s_k(tau - t) / sigma_k^2(tau)
    D(t) = sum_k sum_tau          s_k(tau - t)^2 / sigma_k^2(tau)
    depth(t) = N/D ,  var = 1/D ,  SES = N / sqrt(D)

All correlations are evaluated in the Fourier domain and, by linearity, the
band sum is done *before* the inverse FFT, so each duration costs only one
pair of inverse FFTs per quarter.  The residual r_K (periods >~ 2^K cadences)
is discarded (infinite noise).  Gaps: data are linearly interpolated for the
decomposition but carry zero weight in N and D.
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import median_filter


def _gauss_tf(nfft, sig):
    f = np.fft.rfftfreq(nfft)
    return np.exp(-2 * (np.pi * f * sig) ** 2)


class QuarterWhitener:
    def __init__(self, x, valid, K=11, win_fac=50, min_win=150):
        n = x.size
        self.n = n
        self.nfft = int(2 ** np.ceil(np.log2(2 * n)))
        xi = x.copy()
        idx = np.arange(n)
        if valid.sum() < 10:
            raise ValueError("too few points")
        xi[~valid] = np.interp(idx[~valid], idx[valid], x[valid])
        # reflect padding
        pad = np.concatenate([xi, xi[::-1]])
        pad = np.concatenate([pad, np.zeros(self.nfft - pad.size)])
        X = np.fft.rfft(pad)
        self.K = K
        self.G = [np.ones(self.nfft // 2 + 1)] + [_gauss_tf(self.nfft, 2.0 ** k) for k in range(1, K + 1)]
        m = valid.astype(float)
        self.Y = []   # FFT of (mask * b_k / sigma_k^2)
        self.M = []   # FFT of (mask / sigma_k^2)
        for k in range(1, K + 1):
            Hk = self.G[k - 1] - self.G[k]
            bk = np.fft.irfft(X * Hk, self.nfft)[:n]
            w = min(n, max(min_win, int(win_fac * 2 ** k)))
            # robust running scale: median |b| on a decimated grid, then interpolate
            dec = max(1, w // 20)
            a = np.abs(bk)
            a[~valid] = np.nan
            ad = a[: (n // dec) * dec].reshape(-1, dec)
            with np.errstate(all="ignore"):
                ad = np.nanmedian(ad, axis=1) if dec > 1 else ad[:, 0]
            good = np.isfinite(ad)
            if good.sum() < 2:
                continue
            ad = np.interp(np.arange(ad.size), np.nonzero(good)[0], ad[good])
            sm = median_filter(ad, size=max(1, w // dec) | 1, mode="nearest")
            sig = 1.4826 * np.interp(idx, np.arange(sm.size) * dec + dec / 2, sm)
            sig = np.maximum(sig, 1e-12)
            # redundancy of the undecimated band k (~2^k correlated samples per independent one)
            iv = m / sig**2 * 2.0 ** (-k)
            y = bk * iv
            yp = np.zeros(self.nfft); yp[:n] = y
            mp = np.zeros(self.nfft); mp[:n] = iv
            self.Y.append((k, np.fft.rfft(yp)))
            self.M.append((k, np.fft.rfft(mp)))
        self.valid = valid

    def filter(self, nbox, q=0.0):
        """delta, var for a unit-depth template of nbox cadences whose window starts at index t - nbox//2."""
        nfft = self.nfft
        half = nbox // 2
        u = np.arange(nbox) - (nbox - 1) / 2.0
        hd = nbox / 2.0
        if q > 0:
            tv = np.clip((hd - np.abs(u)) / (q * hd), 0, 1)
        else:
            tv = np.ones(nbox)
        s = np.zeros(nfft)
        # template placed so that correlation output index t corresponds to window start t - half
        pos = (np.arange(nbox) - half) % nfft
        s[pos] = -tv  # transit = negative flux excursion
        S = np.fft.rfft(s)
        num = np.zeros(nfft // 2 + 1, complex)
        den = np.zeros(nfft // 2 + 1, complex)
        for (k, Yk), (_, Mk) in zip(self.Y, self.M):
            Hk = self.G[k - 1] - self.G[k]
            Sk = S * Hk
            num += Yk * np.conj(Sk)
            # s_k^2 must be formed in the time domain
            sk2 = np.fft.irfft(Sk, nfft) ** 2
            den += Mk * np.conj(np.fft.rfft(sk2))
        N = np.fft.irfft(num, nfft)[: self.n]
        D = np.fft.irfft(den, nfft)[: self.n]
        # in-box coverage
        cov = np.convolve(self.valid.astype(float), np.ones(nbox), mode="full")[half: half + self.n]
        ok = (D > 0) & (cov >= 0.5 * nbox)
        delta = np.zeros(self.n); var = np.zeros(self.n)
        delta[ok] = N[ok] / D[ok]
        var[ok] = 1.0 / D[ok]
        return delta, var


_TPL_CACHE = {}


def build_whiteners(grid, K=11):
    """One QuarterWhitener per contiguous quarter block of the grid."""
    out = []
    Q = grid["q"]
    for qq in np.unique(Q[Q >= 0]):
        idx = np.nonzero(Q == qq)[0]
        i0, i1 = idx[0], idx[-1] + 1
        valid = grid["w"][i0:i1] > 0
        if valid.sum() < 500:
            continue
        x = grid["f"][i0:i1] - 1.0
        x = np.where(valid, x, 0.0)
        try:
            out.append((i0, i1, QuarterWhitener(x, valid, K=K)))
        except ValueError:
            pass
    return out


def whitened_ses(grid, whiteners, nbox, q=0.0):
    """delta, var on the full grid (step 1)."""
    n = grid["f"].size
    delta = np.zeros(n); var = np.zeros(n)
    for i0, i1, W in whiteners:
        d, v = W.filter(nbox, q)
        delta[i0:i1] = d; var[i0:i1] = v
    return delta, var


# ---------------------------------------------------------------------------
# Spectral (PSD) whitening: optimal matched filter for stationary Gaussian noise
#   N(t) = sum_f X(f) S*(f) e^{2 pi i f t} / P(f) ,  D = sum_f |S(f)|^2 / P(f)
# with P(f) a robust (median-Welch) PSD of the gap-filled quarter.  Narrow-band
# stellar variability (rotation, pulsation) is notched out at its own
# frequencies only, unlike a polynomial trend or broad wavelet bands.
# ---------------------------------------------------------------------------


class QuarterPSDWhitener:
    def __init__(self, x, valid, seg=1024):
        n = x.size
        self.n = n
        idx = np.arange(n)
        xi = x.copy()
        xi[~valid] = np.interp(idx[~valid], idx[valid], x[valid])
        xi = xi - np.median(xi[valid])
        self.nfft = int(2 ** np.ceil(np.log2(2 * n)))
        pad = np.concatenate([xi, xi[::-1]])
        pad = np.concatenate([pad, np.zeros(self.nfft - pad.size)])
        self.X = np.fft.rfft(pad)
        # median-Welch PSD on the reflected series (robust to transits / outliers)
        seg = min(seg, 2 ** int(np.floor(np.log2(max(64, n)))))
        win = np.hanning(seg)
        segs = []
        for s0 in range(0, 2 * n - seg + 1, seg // 2):
            y = pad[s0:s0 + seg]
            segs.append(np.abs(np.fft.rfft((y - y.mean()) * win)) ** 2)
        Pm = np.median(np.array(segs), axis=0) / np.log(2) / (win**2).sum()
        fseg = np.fft.rfftfreq(seg)
        f = np.fft.rfftfreq(self.nfft)
        # interpolate in log space; floor at small fraction of the white level
        P = np.exp(np.interp(f, fseg, np.log(np.maximum(Pm, 1e-30))))
        self.iP = 1.0 / np.maximum(P, 1e-3 * np.median(Pm[fseg > 0.25]))
        self.valid = valid

    def filter(self, nbox, q=0.0):
        nfft = self.nfft
        half = nbox // 2
        u = np.arange(nbox) - (nbox - 1) / 2.0
        hd = nbox / 2.0
        tv = np.clip((hd - np.abs(u)) / (q * hd), 0, 1) if q > 0 else np.ones(nbox)
        s = np.zeros(nfft)
        s[(np.arange(nbox) - half) % nfft] = -tv
        S = np.fft.rfft(s)
        G = np.conj(S) * self.iP
        N = np.fft.irfft(self.X * G, nfft)[: self.n]
        # Parseval for real rfft: sum_t |s_w|^2 = (|S0|^2 + 2 sum_{f>0}|S|^2 ...)/nfft
        wts = np.full(S.size, 2.0); wts[0] = 1.0; wts[-1] = 1.0
        D0 = (wts * np.abs(S) ** 2 * self.iP).sum() / nfft
        cov = np.convolve(self.valid.astype(float), np.ones(nbox), mode="full")[half: half + self.n] / nbox
        ok = cov >= 0.5
        delta = np.zeros(self.n); var = np.zeros(self.n)
        Dt = D0 * cov
        delta[ok] = N[ok] / D0 / cov[ok] * cov[ok]  # depth estimate from filled data
        var[ok] = 1.0 / Dt[ok]
        return delta, var


def build_psd_whiteners(grid):
    out = []
    Q = grid["q"]
    for qq in np.unique(Q[Q >= 0]):
        idx = np.nonzero(Q == qq)[0]
        i0, i1 = idx[0], idx[-1] + 1
        valid = grid["w"][i0:i1] > 0
        if valid.sum() < 500:
            continue
        x = np.where(valid, grid["f"][i0:i1] - 1.0, 0.0)
        out.append((i0, i1, QuarterPSDWhitener(x, valid)))
    return out
