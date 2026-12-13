"""Probe the injected ephemeris for missed development candidates.

This uses the answers to diagnose losses, never as a detection or a feature.
"""

from pathlib import Path
import sys
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from allium.io import load_star
from allium.preprocess import clean, to_grid
from allium.search import evaluate
from allium.ses import compute_ses

OUT = REPO / "results/dev_full_v4"


def probe(star):
    grid = to_grid(*clean(load_star(star.kic, "inj1")))
    row = dict(
        kic=star.kic, group="strong" if star.Expected_MES >= 15 else "weak", hours=star.i_dur
    )
    for mode in ("whiten", "psd", "local"):
        ses = compute_ses(grid, star.i_dur / 24, step=1, mode=mode)
        e = evaluate(ses, star.i_period, star.i_epoch)
        for key in ("n", "mes", "cr"):
            row[f"{mode}_{key}"] = e[key]
    return row


if __name__ == "__main__":
    dev = pd.read_csv(REPO / "results/kepler_baseline.csv").query("split == 'dev'")
    original = pd.read_csv(OUT / "paired_outcomes.csv")
    sample = dev.merge(original[["kic", "generated"]], validate="one_to_one")
    assert len(sample) == 706
    missed = sample.query("not generated and (Expected_MES >= 15 or 7.1 <= Expected_MES < 10)")
    rows = pd.DataFrame([probe(star) for star in missed.itertuples()])
    rows.to_csv(OUT / "miss_diagnostics.csv", index=False)
    for name, g in rows.groupby("group"):
        for mode in ("whiten", "psd", "local"):
            ok = g[f"{mode}_n"] >= 3
            high = g[f"{mode}_cr"] >= 7
            print(
                name,
                mode,
                len(g),
                "with three events",
                ok.sum(),
                "also clearing CR 7",
                (ok & high).sum(),
            )
