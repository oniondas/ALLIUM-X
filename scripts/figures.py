"""Benchmark figures from results/recovery_*.csv -> docs/fig_*.png"""
import sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from allium.io import ROOT

COLS = {"allium_vet": ("ALLIUM-X search+vetter", "#1f6f8b"), "allium_raw": ("ALLIUM-X search (CR thr.)", "#7fb7c9"),
        "tps": ("Kepler TPS", "#c0504d"), "tps_rv": ("Kepler TPS+Robovetter", "#8c2d2a")}


def recovery_curve(csv, out, title):
    d = pd.read_csv(csv)
    edges = np.array([3, 5, 6, 7.1, 8, 9, 10, 12, 15, 20, 30, 60])
    mid = np.sqrt(edges[1:] * edges[:-1])
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for col, (lab, c) in COLS.items():
        if col not in d:
            continue
        p, lo, hi = [], [], []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (d.Expected_MES >= a) & (d.Expected_MES < b)
            n, k = m.sum(), d.loc[m, col].sum()
            pp = k / n if n else np.nan
            e = np.sqrt(pp * (1 - pp) / n) if n else np.nan
            p.append(pp); lo.append(pp - e); hi.append(pp + e)
        ax.plot(mid, p, "o-", color=c, label=lab, lw=1.8, ms=4)
        ax.fill_between(mid, lo, hi, color=c, alpha=0.15, lw=0)
    ax.set_xscale("log"); ax.set_xlabel("expected MES (DR25 injection)"); ax.set_ylabel("recovery fraction")
    ax.axvline(7.1, color="0.6", ls=":", lw=1)
    ax.set_ylim(-0.02, 1.02); ax.legend(frameon=False, loc="lower right"); ax.set_title(title)
    ax.grid(alpha=0.25)
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    for tag in sys.argv[1:] or ["dev_oof"]:
        p = ROOT / f"results/recovery_{tag}.csv"
        if p.exists():
            recovery_curve(p, ROOT / f"docs/fig_recovery_{tag}.png", f"Injection recovery — {tag.replace('_', ' ')}")
            print("wrote", tag)
