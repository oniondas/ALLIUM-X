"""Draw the README figures from the saved v4 development run.

Run from the root with 'python scripts/readme_figures.py'. Add --transit to
include the light curve if the two KIC 10224459 NPZ files are available.
ALLIUM_ROOT can point to a separate light-curve cache.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from allium.io import load_star
from allium.match import match
from allium.preprocess import clean

BG, GRID, TEXT = "#101d38", "#304366", "#e7eeff"
MINT, LILAC, GOLD = "#61ead6", "#b3aeff", "#ffd083"
KIC = 10224459


def chart(title):
    fig, ax = plt.subplots(figsize=(11.2, 4.35), facecolor=BG)
    fig.subplots_adjust(left=.09, right=.974, bottom=.22, top=.805)
    fig.text(.033, .89, title, fontsize=16, color=TEXT, weight="bold")
    ax.set_facecolor(BG)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8, labelsize=12, colors=TEXT)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID)
    return fig, ax


def save(fig, ax, filename):
    ax.legend(loc="center right", bbox_to_anchor=(1.01, 1.18), ncol=2,
              frameon=False, fontsize=12, handlelength=1.6, labelcolor=TEXT)
    fig.savefig(REPO / "docs" / filename, dpi=185)
    plt.close(fig)


def recovery(frame):
    # Use the same right-closed intervals as the detailed DR25 report.
    edges = [3, 5, 7.1, 8, 9, 10, 12, 15, 20, 30, 60]
    bins = pd.cut(frame.Expected_MES, edges, include_lowest=True)
    groups = frame.groupby(bins, observed=False)
    counts = groups.size()
    if counts.sum() != len(frame) or counts.min() == 0:
        raise ValueError("Check the expected MES bins against the saved sample")
    fig, ax = chart("Recovery by signal strength")
    x = np.arange(len(counts))
    for key, label, offset, color in [
        ("allium_vet", "ALLIUM-X", -.185, MINT),
        ("tps_rv", "TPS + Robovetter", .185, LILAC),
    ]:
        ax.bar(x + offset, groups[key].mean(), width=.32, color=color, label=label)
    ax.set_ylim(0, 1.01)
    ax.set_yticks(np.arange(5) / 4)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlim(-.55, len(x) - .45)
    ax.set_xticks(x, [f"{a}–{b}" for a, b in zip(edges, edges[1:])])
    for i, n in enumerate(counts):
        ax.text(i, -.202, f"n={n}", color="#b6c8e9", ha="center",
                fontsize=11, transform=ax.get_xaxis_transform())
    fig.text(.53, .038, "Expected MES   ·   n = number of development stars",
             ha="center", color=TEXT, fontsize=12)
    save(fig, ax, "recovery.png")


def folded_flux(kind, candidate):
    lc = load_star(KIC, kind)
    if lc is None:
        raise FileNotFoundError(f"Missing data/lc/{kind}/{KIC}.npz under ALLIUM_ROOT")
    t, f, _ = clean(lc)
    cycle = np.rint((t - candidate["t0"]) / candidate["P"])
    hours = (t - candidate["t0"] - cycle * candidate["P"]) * 24
    x, y = [], []
    for orbit in np.unique(cycle):
        window = (cycle == orbit) & (np.abs(hours) <= 10)
        baseline = window & (np.abs(hours) > 4)
        if min(np.count_nonzero(baseline & (hours < 0)), np.count_nonzero(baseline & (hours > 0))) < 6:
            continue
        trend = np.polyfit(hours[baseline], f[baseline], 1)
        x.extend(hours[window])
        y.extend(1e6 * (f[window] / np.polyval(trend, hours[window]) - 1))
    return np.asarray(x), np.asarray(y)


def transit(frame):
    row = frame.set_index("kic").loc[KIC]
    record = REPO / f"results/runs_v4/inj1/{KIC}.json"
    candidate = json.loads(record.read_text())["cands"][0]
    if match(candidate, row.i_period, row.i_epoch, row.i_dur / 24) != "exact":
        raise ValueError("The top candidate no longer matches the injected transit")
    fig, ax = chart(f"KIC {KIC}   /   Flux change (ppm)")
    bins = np.arange(-8, 8, .5)
    for kind, color, marker, label in [
        ("inj1", MINT, "o", "With injection"),
        ("obs", GOLD, "s", "Original observations"),
    ]:
        x, y = folded_flux(kind, candidate)
        med = [np.median(y[(x >= a) & (x < a + .5)]) for a in bins]
        if kind == "inj1":
            ax.scatter(x, y, s=5, alpha=.15, linewidth=0, color=MINT)
        ax.plot(bins + .25, med, color=color, lw=3 if kind == "inj1" else 1.8,
                marker=marker, markersize=5, label=label, zorder=4 if kind == "inj1" else 3)
    ax.set(xlim=(-8, 8), ylim=(-570, 240), xticks=range(-8, 9, 2), yticks=[-400, -200, 0, 200])
    ax.set_xlabel("Hours from predicted transit center", fontsize=13, color=TEXT, labelpad=10)
    save(fig, ax, "kepler-transit.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transit", action="store_true")
    args = parser.parse_args()
    data = pd.read_csv(REPO / "results/recovery_dev_oof_fa0.0013.csv")
    if not (len(data) == 706 and data.kic.is_unique and data.split.eq("dev").all()):
        raise ValueError("Expected 706 unique development stars")
    recovery(data)
    if args.transit:
        transit(data)
