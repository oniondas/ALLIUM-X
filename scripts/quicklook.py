"""Raw (pre-vetting) recovery: is a matched candidate anywhere in the list, and its CR."""
import sys, json, glob; sys.path.insert(0, ".")
import pandas as pd, numpy as np
from allium.match import match
S = pd.read_csv("data/catalogs/sample_bench.csv").set_index("kic")
rows = []
for p in glob.glob("results/runs_v4/inj1/*.json"):
    r = json.load(open(p)); s = S.loc[r["kic"]]
    m = [c for c in r["cands"] if match(c, s.i_period, s.i_epoch, s.i_dur / 24) == "exact"]
    rows.append(dict(kic=r["kic"], exp=s.Expected_MES, tps=s.Recovered == 1, found=bool(m),
                     cr=m[0]["cr"] if m else np.nan))
d = pd.DataFrame(rows)
d["b"] = pd.cut(d.exp, [3, 7.1, 8, 9, 10, 12, 15, 20, 30, 60])
g = d.groupby("b", observed=True)
print(len(d)); print(pd.DataFrame({"n": g.size(), "found_any": g.found.mean().round(3), "found_cr>8": g.cr.apply(lambda x: (x > 8).mean()).round(3), "tps": g.tps.mean().round(3)}))
