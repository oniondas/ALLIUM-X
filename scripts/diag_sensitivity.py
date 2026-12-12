"""Diagnostic: matched-filter MES at the *injected* ephemeris (no search) for several
detrending configurations, compared to the Kepler pipeline's Expected_MES.
Uses dev split only."""
import sys, os
sys.path.insert(0, ".")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import numpy as np, pandas as pd
from multiprocessing import Pool
from allium.io import load_star
from allium.preprocess import clean, to_grid
from allium.ses import compute_ses
from allium.search import evaluate

CONFIGS = {
    "adapt2": dict(adaptive=True, order=2),
    "H1.5_o2": dict(adaptive=False, order=2, Hf=(1.5, 0.5)),
    "H2.5_o2": dict(adaptive=False, order=2, Hf=(2.5, 1.0)),
    "H0.6_o2": dict(adaptive=False, order=2, Hf=(0.6, 0.15)),
    "H3_o3": dict(adaptive=False, order=3, Hf=(3.0, 1.0)),
}

def one(r):
    lc = load_star(int(r["kic"]), "inj1")
    if lc is None:
        return None
    g = to_grid(*clean(lc))
    D = float(np.clip(r["i_dur"] / 24, 1.2 / 24, 16 / 24))
    out = {"kic": r["kic"]}
    for name, c in CONFIGS.items():
        H = c["Hf"][0] * D + c["Hf"][1] if "Hf" in c else None
        best = -99
        for Dx in (0.8 * D, D):
            s = compute_ses(g, Dx, H_days=H, adaptive=c["adaptive"], order=c["order"], step=1)
            e = evaluate(s, r["i_period"], r["i_epoch"])
            best = max(best, e["mes"])
        out[name] = best
    return out

if __name__ == "__main__":
    s = pd.read_csv("data/catalogs/sample_bench.csv")
    s = s[s.split == "dev"].head(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
    with Pool(4) as p:
        res = [x for x in p.map(one, [r for _, r in s.iterrows()]) if x]
    d = pd.DataFrame(res).merge(s, on="kic")
    d.to_csv("results/diag_sensitivity.csv", index=False)
    for name in CONFIGS:
        rat = d[name] / d.Expected_MES
        print(f"{name:10s} median ratio {rat.median():.3f}  q25 {rat.quantile(.25):.3f}  frac MES>7.1 {(d[name]>7.1).mean():.3f}")
    best = d[list(CONFIGS)].max(axis=1)
    print("best-of", (best / d.Expected_MES).median(), (best > 7.1).mean(), "TPS rec", d.Recovered.mean(), "Exp>7.1", (d.Expected_MES > 7.1).mean())
