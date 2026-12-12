"""Select the blind benchmark sample from DR25 INJ1.

Selection (pre-registered before any search code was run):
  * on-target planet injections (INJ1 is all on-target, no EB)
  * star is not a KOI host (avoid real-signal contamination of the injection test)
  * N_Transit >= 3 (searches here require >= 3 transits)
  * Expected_MES drawn ~log-uniform in [3, 60] to sample the detection threshold densely
  * stellar density known (needed for duration priors only; not for injection params)
Writes data/catalogs/sample_bench.csv; split into 'dev' (30%) and 'blind' (70%) halves.
The blind half is never looked at while developing/tuning; it is evaluated once at the end.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, ".")
from allium import catalogs as C
from allium.io import CAT

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2400
rng = np.random.default_rng(20261211)
d = C.inj1()
koi_hosts = set(C.koi().kepid)
urls = pd.read_parquet(CAT / "inj1_lc_urls.parquet")
nq = dict(zip(urls.kic, urls.urls.str.count(r"\|") + 1))
d = d[(d.N_Transit >= 3) & (d.Expected_MES >= 3) & (d.Expected_MES <= 60) & ~d.KIC_ID.isin(koi_hosts)]
d = d[d.KIC_ID.map(nq).fillna(0) >= 8]  # at least 8 quarters of data
# log-uniform weights in Expected_MES
lm = np.log(d.Expected_MES.values)
hist, edges = np.histogram(lm, bins=30)
w = 1.0 / hist[np.clip(np.digitize(lm, edges) - 1, 0, 29)]
idx = rng.choice(len(d), size=N, replace=False, p=w / w.sum())
s = d.iloc[idx].copy()
s["split"] = np.where(rng.random(N) < 0.3, "dev", "blind")
s = s.rename(columns={"KIC_ID": "kic"})
s.to_csv(CAT / "sample_bench.csv", index=False)
print(s.split.value_counts(), s.Expected_MES.describe(), s.i_period.describe(), s.Recovered.mean())
