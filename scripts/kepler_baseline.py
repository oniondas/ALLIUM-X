"""Kepler pipeline baseline on the identical benchmark stars.
  * TPS detection: DR25 INJ1 'Recovered' flag (ephemeris-matched TCE)
  * TPS+Robovetter: recovered AND matched TCE dispositioned PC
  * False alarms: fraction of the same stars that produced any TCE / any Robovetter PC
    in the DR25 inverted (INV) and scrambled (SCR1) runs.
Writes results/kepler_baseline.csv and prints summary."""
import sys; sys.path.insert(0, ".")
import pandas as pd, numpy as np
from allium import catalogs as C
from allium.io import ROOT

s = pd.read_csv(ROOT / "data/catalogs/sample_bench.csv")
rv = C.robovetter("inj1").set_index("tce")
tce_id = s.TCE_ID.fillna("")
s["tps_rec"] = s.Recovered.fillna(0).astype(int) == 1
s["rv_pc"] = [bool(t) and t in rv.index and rv.loc[t, "disp"] == "PC" for t in tce_id]
s["rv_score"] = [rv.loc[t, "score"] if (t and t in rv.index) else np.nan for t in tce_id]
for run in ("inv", "scr1"):
    r = C.robovetter(run)
    s[f"{run}_any_tce"] = s.kic.isin(set(r.kic))
    s[f"{run}_any_pc"] = s.kic.isin(set(r[r.disp == "PC"].kic))
s.to_csv(ROOT / "results/kepler_baseline.csv", index=False)
for sp in ("dev", "blind", None):
    d = s if sp is None else s[s.split == sp]
    print(f"== {sp or 'all'} n={len(d)}")
    print(f"  TPS recovered: {d.tps_rec.mean():.3f}   TPS+RV PC: {d.rv_pc.mean():.3f}")
    for run in ("inv", "scr1"):
        print(f"  {run}: stars with any TCE {d[f'{run}_any_tce'].mean():.4f}, any PC {d[f'{run}_any_pc'].mean():.4f}")
bins = [3, 5, 7.1, 8, 9, 10, 12, 15, 20, 30, 60]
d = s.assign(b=pd.cut(s.Expected_MES, bins))
print(d.groupby("b", observed=True)[["tps_rec", "rv_pc"]].mean().round(3))
