"""Light-curve I/O: download Kepler DR25 (observed and INJ1-injected) quarters,
convert to a compact per-star NPZ cache (float64 time, float32 flux)."""
from __future__ import annotations
import gzip, io, os, re, time, urllib.request
from pathlib import Path
import numpy as np

ROOT = Path(os.environ.get("ALLIUM_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "data"
CAT = DATA / "catalogs"
LC = DATA / "lc"

MAST_KEPLER = "https://archive.stsci.edu/missions/kepler/lightcurves/{k4}/{k9}/kplr{k9}-{ts}_llc.fits"



def _fetch(url: str, retries: int = 4, timeout: float = 60) -> bytes:
    last = None
    for i in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                b = r.read()
            if url.endswith(".gz"):
                b = gzip.decompress(b)
            return b
        except Exception as e:  # network hiccup: back off
            last = e
            time.sleep(2 ** i)
    raise RuntimeError(f"failed {url}: {last}")


def _read_fits_lc(b: bytes):
    from astropy.io import fits
    with fits.open(io.BytesIO(b), memmap=False) as h:
        d = h[1].data
        t = np.asarray(d["TIME"], float)
        f = np.asarray(d["PDCSAP_FLUX"], float)
        e = np.asarray(d["PDCSAP_FLUX_ERR"], float)
        q = np.asarray(d["SAP_QUALITY"], np.int32)
        hdr = h[0].header
        qtr = int(hdr.get("QUARTER", -1))
    return t, f, e, q, qtr


def urls_for(kic: int, kind: str, inj_urls: dict | None = None) -> list[str]:
    """kind: 'inj1' (DR25 INJ1 flux-level-from-pixel injections) or 'obs' (DR25 observed)."""
    k9 = f"{kic:09d}"
    if inj_urls is None:
        import pandas as pd
        df = pd.read_parquet(CAT / "inj1_lc_urls.parquet")
        inj_urls = dict(zip(df.kic, df.urls))
    us = inj_urls[kic].split("|")
    if kind == "inj1":
        return us
    out = []
    for u in us:  # same quarter time stamps as the observed DR25 products
        ts = re.search(r"kplr\d{9}-(\d{13})", u).group(1)
        out.append(MAST_KEPLER.format(k4=k9[:4], k9=k9, ts=ts))
    return out


def download_star(kic: int, kind: str, inj_urls=None, overwrite=False) -> Path | None:
    out = LC / kind / f"{kic}.npz"
    if out.exists() and not overwrite:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    ts, fs, es, qs, qq = [], [], [], [], []
    for u in urls_for(kic, kind, inj_urls):
        try:
            t, f, e, q, qtr = _read_fits_lc(_fetch(u))
        except Exception:
            continue
        ts.append(t); fs.append(f); es.append(e); qs.append(q); qq.append(np.full(t.size, qtr, np.int8))
    if not ts:
        return None
    t = np.concatenate(ts); f = np.concatenate(fs); e = np.concatenate(es)
    q = np.concatenate(qs); qq = np.concatenate(qq)
    o = np.argsort(t, kind="stable")
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, time=t[o], flux=f[o].astype(np.float32), flux_err=e[o].astype(np.float32),
                        quality=q[o], quarter=qq[o])
    os.replace(tmp, out)
    return out


def load_star(kic: int, kind: str):
    """Return dict(time, flux, flux_err, quality, quarter) or None."""
    p = LC / kind / f"{kic}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    return {k: z[k] for k in z.files}

# per-version search outputs (results/runs_v4/<set>/<kic>.json); override with ALLIUM_RUNS
RUNS = ROOT / "results" / os.environ.get("ALLIUM_RUNS", "runs_v4")
FEATS = ROOT / "results" / os.environ.get("ALLIUM_FEATS", "features_v4")
