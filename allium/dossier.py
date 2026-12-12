"""Candidate evidence dossier: one multi-panel figure plus a JSON summary per candidate."""
from __future__ import annotations
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .preprocess import clean, to_grid
from .ses import compute_ses
from .search import evaluate, apply_removals
from .vet import features, _phase_curve


def _detrend_for_display(t, f, D):
    from wotan import flatten
    return flatten(t, f, method="biweight", window_length=max(0.75, 3 * D), return_trend=False)


def make_dossier(lc, cand, out_png, title="", rho_sol=1.0, extra=None):
    c = clean(lc)
    t, f, q = c
    grid = to_grid(t, f, q)
    apply_removals(grid, cand.get("removed_before", []))
    P, t0, D = cand["P"], cand["t0"], cand["D"]
    s = compute_ses(grid, D, step=1)
    e = evaluate(s, P, t0)
    feat = features(grid, cand, rho_sol)
    fl = np.empty_like(f)
    for qq in np.unique(q):
        m = q == qq
        fl[m] = _detrend_for_display(t[m], f[m], D)
    ph = ((t - t0 + 0.5 * P) % P) - 0.5 * P
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.28)
    ax = fig.add_subplot(gs[0, :])
    ax.plot(t, f, ",k", alpha=0.5)
    for k in e["k"]:
        ax.axvline(t0 + k * P, color="r", alpha=0.3, lw=0.8)
    ax.set_xlabel("BKJD"); ax.set_ylabel("PDCSAP rel. flux"); ax.set_title(title)
    ax = fig.add_subplot(gs[1, 0])
    w = min(3 * D, 0.5 * P)
    m = np.abs(ph) < w
    ax.plot(ph[m] * 24, (fl[m] - 1) * 1e6, ".", color="0.6", ms=1)
    nb = 24
    bins = np.linspace(-w, w, nb + 1)
    idx = np.digitize(ph[m], bins)
    yb = [np.nanmedian((fl[m][idx == i] - 1) * 1e6) if (idx == i).sum() >= 2 else np.nan for i in range(1, nb + 1)]
    ax.plot(0.5 * (bins[1:] + bins[:-1]) * 24, yb, "o-", color="C3", ms=3)
    ax.axhline(-e["depth"] * 1e6, color="C0", ls="--", lw=1)
    ax.set_xlabel("hours from mid-transit"); ax.set_ylabel("ppm"); ax.set_title(f"fold P={P:.5f} d, D={D*24:.2f} h")
    ax = fig.add_subplot(gs[1, 1])
    ax.errorbar(e["k"], e["depth_k"] * 1e6, e["sig_k"] * 1e6, fmt="o", color="k")
    ax.axhline(e["depth"] * 1e6, color="C3")
    ax.axhline(0, color="0.5", lw=0.5)
    ax.set_xlabel("transit number"); ax.set_ylabel("depth (ppm)"); ax.set_title("per-transit depths (whitened MF)")
    ax = fig.add_subplot(gs[1, 2])
    offs, pm = _phase_curve(s, P, t0, D)
    ax.plot(offs / P, pm, "k-", lw=0.8)
    ax.set_xlabel("phase"); ax.set_ylabel("MES"); ax.set_title("MES vs epoch offset (secondary / noise)")
    ax = fig.add_subplot(gs[2, 0])
    odd = (e["k"] % 2) == 1
    for sel, col, lab in ((odd, "C0", "odd"), (~odd, "C1", "even")):
        kk = e["k"][sel]
        if kk.size == 0:
            continue
        mm = np.zeros(t.size, bool)
        for k in kk:
            mm |= np.abs(t - (t0 + k * P)) < w
        pp = ph[mm]
        idx = np.digitize(pp, bins)
        yb = [np.nanmedian((fl[mm][idx == i] - 1) * 1e6) if (idx == i).sum() >= 2 else np.nan for i in range(1, nb + 1)]
        ax.plot(0.5 * (bins[1:] + bins[:-1]) * 24, yb, "o-", color=col, ms=3, label=lab)
    ax.legend(); ax.set_xlabel("hours"); ax.set_ylabel("ppm"); ax.set_title(f"odd/even ({feat['oddeven_sig']:.1f} σ)")
    ax = fig.add_subplot(gs[2, 1])
    m2 = np.abs(((t - t0) % P) / P - 0.5) * P < w
    ph2 = ((t - t0) % P) - 0.5 * P
    ax.plot(ph2[m2] * 24, (fl[m2] - 1) * 1e6, ".", color="0.6", ms=1)
    idx = np.digitize(ph2[m2], bins)
    yb = [np.nanmedian((fl[m2][idx == i] - 1) * 1e6) if (idx == i).sum() >= 2 else np.nan for i in range(1, nb + 1)]
    ax.plot(0.5 * (bins[1:] + bins[:-1]) * 24, yb, "o-", color="C2", ms=3)
    ax.set_xlabel("hours from phase 0.5"); ax.set_title("secondary eclipse window")
    ax = fig.add_subplot(gs[2, 2]); ax.axis("off")
    rows = [("MES / CR", f"{e['mes']:.2f} / {e['cr']:.2f}"), ("N transits", f"{e['n']}"),
            ("depth", f"{e['depth']*1e6:.0f} ± {e['depth_err']*1e6:.0f} ppm"),
            ("χ²/dof", f"{feat['chi2r']:.2f}"), ("LOO min MES frac", f"{feat['loo_min']:.2f}"),
            ("sec/primary", f"{feat['sec_ratio']:.2f}"), ("phase z", f"{feat['phase_z']:.1f}"),
            ("dur / circular", f"{np.exp(feat['dur_ratio_log']):.2f}"), ("edge frac", f"{feat['edge_frac']:.2f}")]
    if extra:
        rows += [(k, str(v)) for k, v in extra.items()]
    for i, (k, v) in enumerate(rows):
        ax.text(0, 1 - i * 0.075, f"{k}: {v}", fontsize=10, family="monospace", transform=ax.transAxes)
    fig.savefig(out_png, dpi=110, bbox_inches="tight")
    plt.close(fig)
    summ = {k: (float(v) if isinstance(v, (float, np.floating, int, np.integer)) else v) for k, v in feat.items()}
    summ.update(P=P, t0=t0, D=D)
    return summ
