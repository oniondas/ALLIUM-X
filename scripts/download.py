"""Parallel download of Kepler light curves into the NPZ cache.
usage: python scripts/download.py <sample.csv> <kind:inj1|obs> [nthreads] [split]"""
import sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
sys.path.insert(0, ".")
from allium.io import download_star, CAT

sample, kind = sys.argv[1], sys.argv[2]
nt = int(sys.argv[3]) if len(sys.argv) > 3 else 12
s = pd.read_csv(sample)
if len(sys.argv) > 4:
    s = s[s.split == sys.argv[4]]
urls = pd.read_parquet(CAT / "inj1_lc_urls.parquet")
inj = dict(zip(urls.kic, urls.urls))
t0 = time.time(); n = 0
with ThreadPoolExecutor(nt) as ex:
    fut = {ex.submit(download_star, int(k), kind, inj): k for k in s.kic}
    for f in as_completed(fut):
        n += 1
        try:
            r = f.result()
        except Exception as e:
            r = e
        if r is None or isinstance(r, Exception):
            print("FAIL", fut[f], r, flush=True)
        if n % 50 == 0:
            print(f"{kind}: {n}/{len(s)} {time.time()-t0:.0f}s", flush=True)
print("done", kind, n, time.time() - t0)
