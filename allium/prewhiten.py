r"""Per-quarter iterative sinusoid prewhitening (coherent pulsators: delta Sct, gamma Dor,
rotational modulation with stable spots, multi-mode red-giant-branch oscillators).

Applied only after a dominant short-period signal has been found and its folded profile
subtracted (search.remove_signal), i.e. on stars whose variability is known to dominate.
Within each quarter the Lomb-Scargle amplitude spectrum of the residual (0.25-24 c/d) is
computed; the highest peak is refined, all selected frequencies are re-fitted jointly by
linear least squares, and the procedure stops when the highest peak amplitude is below
`snr` times the median spectral amplitude (a robust noise level), or after `max_terms`.

Transit safety: a transit train of depth d, duty cycle q has harmonic amplitudes
<~ 2 d q per frequency, spread over ~1/q harmonics; for a signal detectable only after the
variability is removed these are far below the stopping threshold, while signals strong
enough to have harmonics above it are detected (and recorded) in the earlier pass.
"""
from __future__ import annotations
import numpy as np
from astropy.timeseries import LombScargle


def _design(t, freqs):
    cols = [np.ones_like(t)]
    for f in freqs:
        a = 2 * np.pi * f * t
        cols += [np.sin(a), np.cos(a)]
    return np.column_stack(cols)


def prewhiten_quarter(t, x, fmin=0.25, fmax=24.0, snr=5.0, max_terms=30, ofac=5):
    T = t[-1] - t[0]
    if T < 5 or t.size < 200:
        return np.zeros_like(x), []
    df = 1.0 / (ofac * T)
    freq = np.arange(fmin, fmax, df)
    tt = t - t.mean()
    resid = x - np.median(x)
    chosen = []
    model = np.zeros_like(x)
    for _ in range(max_terms):
        p = LombScargle(tt, resid, fit_mean=True, center_data=True, normalization="psd").power(freq, method="fast")
        amp = np.sqrt(np.maximum(p, 0) * 4.0 / tt.size)
        i = int(np.argmax(amp))
        if amp[i] < snr * np.median(amp):
            break
        fl = np.linspace(freq[max(i - 1, 0)], freq[min(i + 1, freq.size - 1)], 21)
        pl = LombScargle(tt, resid, normalization="psd").power(fl)
        chosen.append(float(fl[int(np.argmax(pl))]))
        A = _design(tt, chosen)
        AtA = A.T @ A  # normal equations: same solution as lstsq for this well-conditioned basis, ~100x faster
        try:
            c = np.linalg.solve(AtA, A.T @ x)
        except np.linalg.LinAlgError:
            c, *_ = np.linalg.lstsq(A, x, rcond=None)
        model = A[:, 1:] @ c[1:]
        resid = x - c[0] - model
    return model, chosen


def prewhiten_grid(grid, **kw):
    """In place on a uniform grid (search.to_grid output). Returns number of terms per quarter."""
    t, f, w, q = grid["t"], grid["f"], grid["w"], grid["q"]
    nterms = {}
    for qq in np.unique(q[q >= 0]):
        m = (q == qq) & (w > 0)
        if m.sum() < 200:
            continue
        model, ch = prewhiten_quarter(t[m], f[m], **kw)
        f[m] = f[m] - model
        nterms[int(qq)] = len(ch)
    for k in [k for k in grid if k.startswith("_wh")]:
        del grid[k]
    return nterms
