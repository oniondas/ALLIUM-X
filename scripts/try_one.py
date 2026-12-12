import sys, time, numpy as np, pandas as pd
sys.path.insert(0,'.')
from allium.io import load_star
from allium.search import search_star, Config
s=pd.read_csv('data/catalogs/sample_bench.csv'); s=s[s.split=='dev']
import os
have=[int(f[:-4]) for f in os.listdir('data/lc/inj1') if 'tmp' not in f]
s=s[s.kic.isin(have)].head(int(sys.argv[1]) if len(sys.argv)>1 else 5)
for _,r in s.iterrows():
    lc=load_star(r.kic,'inj1'); t=time.time()
    res=search_star(lc)
    dtm=time.time()-t
    print(f"KIC {r.kic} inj P={r.i_period:.3f} t0={r.i_epoch:.3f} D={r.i_dur:.2f}h expMES={r.Expected_MES:.1f} TPSrec={r.Recovered} | {dtm:.1f}s {res[0]['timings'] if res else ''}")
    for c in res:
        print(f"   P={c['P']:.4f} t0={c['t0']:.3f} D={c['D']*24:.2f}h MES={c['mes']:.2f} CR={c['cr']:.2f} n={c['n']} chi2={c['chi2']:.1f}")
