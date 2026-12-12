"""Compute vetting features for all candidates in results/runs/<set>/ (resumable).
usage: python scripts/featurize.py <set> [nproc]  -> results/features/<set>.parquet"""
import os, sys, json
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from allium.io import ROOT, RUNS, FEATS
from allium.preprocess import clean, to_grid
from allium.vet import features
from allium.search import apply_removals
from allium import catalogs as C
sys.path.insert(0, str(ROOT / "scripts"))
from run_batch import get_lc

OUT = FEATS
RHO = {}

def work(path):
    rec = json.loads(open(path).read())
    if not rec["cands"]:
        return []
    lc = get_lc(rec["kic"], rec["set"])
    c = clean(lc)
    rho = RHO.get(rec["kic"], 1.0)
    rows = []
    crs = [x["cr"] for x in rec["cands"]]
    grids = {}
    for i, cand in enumerate(rec["cands"]):
        key = len(cand.get("removed_before", []))
        if key not in grids:  # replay the signal removals that preceded this candidate's search pass
            g = to_grid(*c)
            apply_removals(g, cand.get("removed_before", []))
            grids[key] = (g, {})
        grid, cache = grids[key]
        try:
            f = features(grid, cand, rho, [x for j, x in enumerate(crs) if j != i], cache)
        except Exception as e:
            f = None
        if f is None:
            continue
        f.update(kic=rec["kic"], set=rec["set"], rank=cand["rank"], P=cand["P"], t0=cand["t0"], D=cand["D"],
                 removed=cand.get("removed", False), npass=cand.get("pass", 0))
        rows.append(f)
    return rows

if __name__ == "__main__":
    kind = sys.argv[1]
    nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    st = C.stellar()
    RHO.update((st.dens / 1.408).clip(0.01, 100).to_dict())
    OUT.mkdir(parents=True, exist_ok=True)
    outp = OUT / f"{kind}.parquet"
    done = set()
    old = None
    if outp.exists():
        old = pd.read_parquet(outp); done = set(old.kic)
    paths = [p for p in sorted((RUNS / kind).glob("*.json")) if int(p.stem) not in done]
    with Pool(nproc) as pool:
        rows = [r for rs in pool.imap_unordered(work, paths, chunksize=4) for r in rs]
    df = pd.DataFrame(rows)
    if old is not None:
        df = pd.concat([old, df], ignore_index=True)
    df.to_parquet(outp)
    print(kind, len(paths), "new stars;", len(df), "candidates total")
