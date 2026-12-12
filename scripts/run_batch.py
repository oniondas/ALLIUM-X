"""Resumable batch search.  usage:
  python scripts/run_batch.py <set> [split] [max_n] [nproc]
sets: inj1 (DR25 injected LCs), obs (observed), inv (inverted obs), scr1 (scrambled obs)
Writes results/runs/<set>/<kic>.json"""
import os, sys, json, time
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from allium.io import load_star, ROOT, RUNS
from allium.search import search_star, Config
from allium.negctl import invert, scramble, YEAR_PERMS
from allium import catalogs as C

OUT = RUNS
RHO = None


def get_lc(kic, kind):
    if kind == "inj1":
        return load_star(kic, "inj1")
    lc = load_star(kic, "obs")
    if lc is None:
        return None
    if kind == "inv":
        return invert(lc)
    if kind.startswith("scr"):
        return scramble(lc, YEAR_PERMS[kind])
    return lc


def work(args):
    kic, kind, rho = args
    p = OUT / kind / f"{kic}.json"
    if p.exists():
        return None
    t = time.time()
    try:
        lc = get_lc(kic, kind)
        res = [] if lc is None else search_star(lc, rho_sol=rho, cfg=Config())
        err = None
    except Exception as e:  # keep going; record failure
        res, err = [], repr(e)
    cands = [{k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in c.items()
              if k in ("P", "t0", "D", "mes", "cr", "rcr", "n", "chi2", "depth", "depth_err", "coarse_cr", "rank",
                       "pass", "removed", "removed_before")}
             for c in res]
    for c in cands:
        c["n"] = int(c["n"]); c["rank"] = int(c["rank"]); c["pass"] = int(c.get("pass", 0))
        c["removed"] = bool(c.get("removed", False))
        c["removed_before"] = [{k: float(v) for k, v in r.items()} for r in c.get("removed_before", [])]
    rec = {"kic": int(kic), "set": kind, "cands": cands, "time": time.time() - t, "err": err,
           "T": float(res[0]["T"]) if res else None}
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    os.replace(tmp, p)
    return kic


if __name__ == "__main__":
    kind = sys.argv[1]
    split = sys.argv[2] if len(sys.argv) > 2 else "all"
    max_n = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
    nproc = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    s = pd.read_csv(ROOT / "data/catalogs/sample_bench.csv")
    if split != "all":
        s = s[s.split == split]
    s = s.head(max_n)
    st = C.stellar()
    rho = (st.dens.reindex(s.kic).fillna(1.408) / 1.408).clip(0.01, 100).values
    (OUT / kind).mkdir(parents=True, exist_ok=True)
    jobs = [(int(k), kind, float(r)) for k, r in zip(s.kic, rho)]
    t0 = time.time(); n = 0
    with Pool(nproc, maxtasksperchild=50) as pool:
        for r in pool.imap_unordered(work, jobs, chunksize=1):
            n += 1
            if n % 25 == 0:
                print(f"{kind}/{split}: {n}/{len(jobs)}  {time.time()-t0:.0f}s", flush=True)
    print("done", kind, split, n, time.time() - t0, flush=True)
