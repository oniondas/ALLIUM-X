"""Free extra compute: run the remaining v4 searches as N parallel private Kaggle CPU notebooks
(4 cores, <= 12 h each).  Code (.snap/v4) and light-curve caches come from the Azure blob used by
azure_worker.py; each notebook uploads results_kaggle_<i>.tgz every 10 minutes and at the end.

usage:
  python scripts/kaggle_worker.py up N        # build assignments for everything not yet done, push N notebooks
  python scripts/kaggle_worker.py status
  python scripts/kaggle_worker.py pull        # download + merge into results/runs_v4 (never overwrites)
Auth: KAGGLE_API_TOKEN (or ~/.kaggle) ; needs the Kaggle account to allow internet in notebooks.
"""
import io, json, os, shutil, subprocess, sys, tarfile, tempfile
from pathlib import Path
import pandas as pd, requests

ROOT = Path(__file__).resolve().parents[1]
AZ = json.loads((ROOT / ".cache/azure_state.json").read_text())
STATE = ROOT / ".cache/kaggle_state.json"
USER = os.environ.get("KAGGLE_USERNAME", "dasonion")
RUNS = ROOT / "results/runs_v4"


def blob(name):
    return f"https://{AZ['acct']}.blob.core.windows.net/allium/{name}?{AZ['sas']}"


def done_set():
    d = set()
    for base in [RUNS, *ROOT.glob("results/*/results/runs_v4")]:
        for p in base.glob("*/*.json"):
            d.add((p.parent.name, int(p.stem)))
    return d


def remaining():
    S = pd.read_csv(ROOT / "data/catalogs/sample_bench.csv")
    dev, bl = S[S.split == "dev"], S[S.split == "blind"]
    plan = [("scr1", dev.kic), ("inv", bl.kic.head(900)), ("scr1", bl.kic.head(900)),
            ("inj1", bl.kic), ("obs", S.kic)]
    d = done_set()
    return [(k, int(x)) for k, ks in plan for x in ks if (k, int(x)) not in d]


KERNEL = r'''
import os, sys, json, time, tarfile, subprocess, threading, requests
SHARD = __SHARD__
URL = __URLS__
W = "/tmp/allium"; os.makedirs(W + "/data/lc", exist_ok=True); os.chdir(W)
def fetch(url, dest):
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for ch in r.iter_content(1 << 22): f.write(ch)
fetch(URL["code"], "/tmp/code.tgz"); tarfile.open("/tmp/code.tgz").extractall(W)
for k in ("lci", "lco"):
    fetch(URL[k], "/tmp/lc.tar"); tarfile.open("/tmp/lc.tar").extractall(W + "/data/lc"); os.remove("/tmp/lc.tar")
fetch(URL["assign"], W + "/assign.json")
print("setup done", len(json.load(open(W + "/assign.json"))), "jobs", os.cpu_count(), "cpus", flush=True)
def upload():
    subprocess.run(["tar", "czf", "/tmp/res.tgz", "-C", W, "results", "logs"], check=False)
    try:
        requests.put(URL["res"], data=open("/tmp/res.tgz", "rb").read(), headers={"x-ms-blob-type": "BlockBlob"}, timeout=600)
    except Exception as e:
        print("upload failed", e, flush=True)
stop = False
def loop():
    while not stop:
        time.sleep(600); upload()
threading.Thread(target=loop, daemon=True).start()
os.makedirs(W + "/logs", exist_ok=True)
env = dict(os.environ, ALLIUM_ROOT=W, NUMBA_NUM_THREADS="1")
p = subprocess.run([sys.executable, "scripts/run_assign.py", "assign.json", str(os.cpu_count())], env=env,
                   stdout=open(W + "/logs/run.log", "w"), stderr=subprocess.STDOUT)
open(W + "/logs/ALLDONE", "w").write(str(p.returncode))
stop = True; upload(); print("finished", p.returncode, flush=True)
'''


def kernel_slug(i):
    return f"allium-x-worker-{i}"


def up(n):
    from oci_worker import code_tarball  # same packing as the OCI worker (frozen .snap/v4)
    r = requests.put(blob("code_v4.tgz"), data=code_tarball(ROOT / ".snap/v4"), headers={"x-ms-blob-type": "BlockBlob"}, timeout=600)
    r.raise_for_status()
    jobs = remaining()
    shards = [jobs[i::n] for i in range(n)]
    print(len(jobs), "jobs ->", [len(s) for s in shards])
    for i, sh in enumerate(shards):
        requests.put(blob(f"assign_{i}.json"), data=json.dumps(sh), headers={"x-ms-blob-type": "BlockBlob"}, timeout=120).raise_for_status()
        push(i)
    STATE.write_text(json.dumps({"n": n}))


def push(i, gpu=False):
    """(Re)push notebook i for an already-uploaded assign_<i>.json (gpu=True: GPU session, used only for its 4 CPUs)."""
    urls = {"code": blob("code_v4.tgz"), "lci": blob("lc_inj1.tar"), "lco": blob("lc_obs.tar"),
            "assign": blob(f"assign_{i}.json"), "res": blob(f"results_kaggle_{i}.tgz")}
    d = Path(tempfile.mkdtemp())
    (d / "worker.py").write_text(KERNEL.replace("__SHARD__", str(i)).replace("__URLS__", json.dumps(urls)))
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/{kernel_slug(i)}", "title": kernel_slug(i), "code_file": "worker.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_tpu": False,
        "enable_internet": True, "dataset_sources": [], "competition_sources": [], "kernel_sources": []}))
    out = subprocess.run(["kaggle", "kernels", "push", "-p", str(d)], capture_output=True, text=True)
    print(i, (out.stdout + out.stderr).strip()[-200:])
    shutil.rmtree(d)


def status():
    n = json.loads(STATE.read_text())["n"]
    for i in range(n):
        out = subprocess.run(["kaggle", "kernels", "status", f"{USER}/{kernel_slug(i)}"], capture_output=True, text=True)
        print(i, (out.stdout + out.stderr).strip()[-120:])


def pull():
    n = json.loads(STATE.read_text())["n"]
    new = 0
    for i in range(n):
        r = requests.get(blob(f"results_kaggle_{i}.tgz"), timeout=600)
        if r.status_code != 200:
            print(i, "no results yet"); continue
        dest = ROOT / "results" / f"kaggle_{i}"
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(r.content)) as tf:
            tf.extractall(dest, filter="data")
        cnt = 0
        for p in (dest / "results/runs_v4").glob("*/*.json"):
            q = RUNS / p.parent.name / p.name
            q.parent.mkdir(parents=True, exist_ok=True)
            cnt += 1
            if not q.exists():
                shutil.copy2(p, q); new += 1
        print(i, cnt, "results", "ALLDONE" if (dest / "logs/ALLDONE").exists() else "running")
    print("merged", new, "new files into results/runs_v4")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "scripts"))
    {"up": lambda: up(int(sys.argv[2])), "status": status, "pull": pull,
     "push": lambda: push(int(sys.argv[2]), len(sys.argv) > 3 and sys.argv[3] == "gpu")}[sys.argv[1]]()
