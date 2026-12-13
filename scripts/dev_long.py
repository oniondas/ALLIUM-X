"""Search physically eligible development curves with four extra long templates.

Uses the usual raw light-curve cache and stellar catalog. Writes a separate
checkpoint per curve, including empty searches, and a dev-only feature table.
"""

import os
from multiprocessing import Pool
from pathlib import Path
import json
import sys

for key in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from allium.io import CAT, ROOT
from allium.preprocess import clean, to_grid
from allium.search import Config, search_star, period_range_for_duration
from allium.vet import features
from run_batch import get_lc

CACHE = ROOT / "results/long_dev"
OUT = REPO / "results/dev_full_v4"
HOURS = np.array([32.0, 44.0, 60.0, 82.0])
KINDS = ("inj1", "inv", "scr1")


def assignments(stars, stellar):
    """Use a conservative 1,500-day upper bound for the DR25 observing span."""
    density = (stellar.dens.fillna(1.408) / 1.408).clip(0.01, 100)
    for k in sorted(stars):
        rho = float(density.loc[k])
        lo, hi = period_range_for_duration(HOURS[0] / 24, rho, 0.5, 750)
        if lo < hi:
            for kind in KINDS:
                yield k, kind, rho


def process(job):
    k, kind, rho = job
    path = CACHE / f"{kind}-{k}.json"
    lc = get_lc(k, kind)
    if lc is None:
        raise FileNotFoundError(f"Missing light curve for {kind}, KIC {k}")
    if not path.exists():
        cfg = Config()
        cfg.durations = HOURS / 24
        cs = search_star(lc, rho, cfg)
        if any(c.get("removed") or c.get("removed_before") for c in cs):
            raise ValueError("Cannot use original flux for a multi-pass search")
        rows = [{x: float(c[x]) for x in ("P", "t0", "D", "cr", "mes", "n")} for c in cs]
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, allow_nan=False))
        tmp.replace(path)
    candidates = json.loads(path.read_text())
    if not candidates:
        return []
    grid = to_grid(*clean(lc))
    cache, rows = {}, []
    for rank, c in enumerate(candidates):
        others = [x["cr"] for j, x in enumerate(candidates) if rank != j]
        row = features(grid, c, rho, others, cache)
        if row is None:
            raise ValueError(f"Cannot score {path.name} candidate {rank}")
        row.update(kic=k, set=kind, rank=rank, P=c["P"], t0=c["t0"], D=c["D"])
        rows.append(row)
    return rows


if __name__ == "__main__":
    sample = pd.read_csv(REPO / "results/kepler_baseline.csv").query("split == 'dev'")
    assert len(sample) == sample.kic.nunique() == 706
    stellar = pd.read_csv(CAT / "dr25_stellar.csv").set_index("kepid")
    jobs = list(assignments(sample.kic, stellar))
    assert len(jobs) == 846
    CACHE.mkdir(parents=True, exist_ok=True)
    with Pool(4) as pool:
        data = [row for rows in pool.imap(process, jobs) for row in rows]
    pd.DataFrame(data).to_parquet(OUT / "long_features.parquet", index=False)
    pd.DataFrame(jobs, columns=["kic", "set", "rho"]).to_csv(OUT / "long_curves.csv", index=False)
    print(f"{len(jobs)} curves, {len(data)} candidates")
