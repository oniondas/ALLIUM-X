"""Compute-efficiency + raw-recovery comparison against the community-standard baseline
(wotan biweight + astropy BLS, Ofir-optimal period grid, identical durations / period ranges /
>=3 transits).  Same stars, same machine, single thread, run sequentially and interleaved so both
see the same load.  usage: python scripts/bench_bls.py [n_stars]  -> results/bench_bls.csv"""
import os, sys, time, json
os.environ["NUMBA_NUM_THREADS"] = "1"; os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from allium.io import load_star, ROOT
from allium.search import search_star, Config, default_durations
from allium.baselines import bls_search
from allium.match import match
from allium import catalogs as C

n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
S = pd.read_csv(ROOT / "data/catalogs/sample_bench.csv")
S = S[(S.split == "dev") & (S.Expected_MES >= 7.1) & (S.Expected_MES < 20)].sample(n, random_state=7)
st = C.stellar()
out = ROOT / "results/bench_bls.csv"
done = set(pd.read_csv(out).kic) if out.exists() else set()
search_star(load_star(int(S.kic.iloc[0]), "inj1"))  # numba warm-up (JIT compile not counted)
for r in S.itertuples():
    if r.kic in done:
        continue
    rho = float(np.clip(st.dens.get(r.kic, 1.408) / 1.408, 0.01, 100))
    lc = load_star(int(r.kic), "inj1")
    t = time.process_time(); a = search_star(lc, rho); ta = time.process_time() - t
    t = time.process_time(); b, info = bls_search(lc, rho, durations=default_durations(), n_peaks=4); tb = time.process_time() - t
    m = lambda cs: any(match(c, r.i_period, r.i_epoch, r.i_dur / 24) == "exact" for c in cs)
    row = dict(kic=r.kic, exp=r.Expected_MES, t_allium=ta, t_bls=tb, nper_allium=a[0]["timings"]["nper"] if a else 0,
               nper_bls=info["nper"], allium_found=m(a), bls_found_top4=m(b), allium_top1=m(a[:1]), bls_top1=m(b[:1]))
    pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
    print(row, flush=True)
