"""Run an explicit assignment list (JSON [[kind, kic], ...]) with the frozen search; resumable.
Used by remote workers (scripts/kaggle_worker.py).  usage: run_assign.py <assign.json> [nproc]"""
import os, sys, json, time
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
import run_batch as RB
from allium import catalogs as C

if __name__ == "__main__":
    jobs = json.load(open(sys.argv[1]))
    nproc = int(sys.argv[2]) if len(sys.argv) > 2 else os.cpu_count()
    st = C.stellar()
    dens = st.dens.fillna(1.408).to_dict()
    args = []
    for kind, kic in jobs:
        (RB.OUT / kind).mkdir(parents=True, exist_ok=True)
        args.append((int(kic), kind, float(min(100, max(0.01, dens.get(int(kic), 1.408) / 1.408)))))
    t0 = time.time(); n = 0
    with Pool(nproc, maxtasksperchild=50) as pool:
        for _ in pool.imap_unordered(RB.work, args, chunksize=1):
            n += 1
            if n % 25 == 0:
                print(f"{n}/{len(args)} {time.time()-t0:.0f}s", flush=True)
    print("done", n, time.time() - t0, flush=True)
