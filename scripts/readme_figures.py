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

BG, GRID, TEXT = "#05152b", "#243e5e", "#d4e5fa"
BLUE, AMBER = "#59b9ff", "#ffbf50"
KIC = 10224459


def chart(title, subtitle):
    fig, ax = plt.subplots(figsize=(12, 5.15), facecolor=BG)
    fig.subplots_adjust(left=.092, right=.964, bottom=.205, top=.742)
    fig.text(.035, .88, title, fontsize=18, color="white", weight="bold")
    fig.text(.035, .806, subtitle, fontsize=12, color=TEXT)
    ax.set_facecolor(BG)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=9, labelsize=12, colors=TEXT)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.85)
    return fig, ax


def save(fig, ax, filename):
    ax.legend(loc="upper right", bbox_to_anchor=(1.012, 1.34), ncol=2,
              frameon=False, fontsize=12, handlelength=1.35, columnspacing=1.6,
              labelcolor="white")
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
    fig, ax = chart("Injection recovery", "706 development stars grouped by expected MES")
    x = np.arange(len(counts))
    for key, label, offset, color in [
        ("allium_vet", "ALLIUM-X", -.17, BLUE),
        ("tps_rv", "TPS + Robovetter", .17, AMBER),
    ]:
        ax.bar(x + offset, groups[key].mean(), width=.275, color=color, label=label)
    ax.set_ylim(0, 1.01)
    ax.set_yticks(np.arange(5) / 4)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlim(-.55, len(x) - .45)
    ax.set_xticks(x, [f"{a}–{b}" for a, b in zip(edges, edges[1:])])
    for i, n in enumerate(counts):
        ax.text(i, -.185, str(n), color="#a6bedb", ha="center",
                fontsize=11, transform=ax.get_xaxis_transform())
    ax.text(-.032, -.09, "MES", color=TEXT, fontsize=11, weight="bold",
            ha="right", transform=ax.transAxes)
    ax.text(-.032, -.185, "Stars", color="#a6bedb", fontsize=11, weight="bold",
            ha="right", transform=ax.transAxes)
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
        sides = (hours < 0, hours > 0)
        if min(np.count_nonzero(baseline & side) for side in sides) < 6:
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
    fig, ax = chart(f"KIC {KIC}", "Relative brightness change in parts per million")
    bins = np.arange(-8, 8, .5)
    for kind, color, marker, label in [
        ("inj1", BLUE, "o", "With injection"),
        ("obs", AMBER, "s", "Original observations"),
    ]:
        x, y = folded_flux(kind, candidate)
        med = [np.median(y[(x >= a) & (x < a + .5)]) for a in bins]
        if kind == "inj1":
            ax.scatter(x, y, s=5, alpha=.115, linewidth=0, color=BLUE)
        ax.plot(bins + .25, med, color=color, lw=3 if kind == "inj1" else 1.8,
                marker=marker, markersize=5.5, label=label, zorder=4 if kind == "inj1" else 3)
    ax.set(xlim=(-8, 8), ylim=(-570, 240), xticks=range(-8, 9, 2), yticks=[-400, -200, 0, 200])
    ax.set_xlabel("Hours from predicted transit center", fontsize=13, color=TEXT, labelpad=10)
    save(fig, ax, "kepler-transit.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transit", action="store_true")
    args = parser.parse_args()
    data = pd.read_csv(REPO / "results/dev_full_v4/recovery_dev_oof_fa0.0013.csv")
    if not (len(data) == 706 and data.kic.is_unique and data.split.eq("dev").all()):
        raise ValueError("Expected 706 unique development stars")
    recovery(data)
    if args.transit:
        transit(data)
