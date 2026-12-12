"""Catalog readers for DR25 simulated-data tables, KOI/TCE lists and stellar properties."""
from __future__ import annotations
import numpy as np, pandas as pd
from .io import CAT


def read_ipac(path) -> pd.DataFrame:
    with open(path) as f:
        lines = f.readlines()
    hdr = [i for i, l in enumerate(lines) if l.startswith("|")]
    names = [c.strip() for c in lines[hdr[0]].strip().strip("|").split("|")]
    df = pd.read_csv(path, skiprows=hdr[-1] + 1, sep=r"\s+", names=names, na_values=["null"], engine="c")
    return df


def inj1() -> pd.DataFrame:
    p = CAT / "inj1_plti.parquet"
    if p.exists():
        return pd.read_parquet(p)
    df = read_ipac(CAT / "kplr_dr25_inj1_plti.txt")
    df.to_parquet(p)
    return df


def robovetter(run: str) -> pd.DataFrame:
    rows = []
    with open(CAT / f"kplr_dr25_{run}_robovetter_output.txt") as f:
        for l in f:
            if l.startswith("#") or not l.strip():
                continue
            s = l.split()
            rows.append((s[0], float(s[1]), s[2], int(s[3]), int(s[4]), int(s[5]), int(s[6])))
    df = pd.DataFrame(rows, columns=["tce", "score", "disp", "fl_nt", "fl_ss", "fl_co", "fl_em"])
    df["kic"] = df.tce.str.slice(0, 9).astype(int)
    return df


def koi() -> pd.DataFrame:
    return pd.read_csv(CAT / "koi_cumulative.csv")


def tce_obs() -> pd.DataFrame:
    return pd.read_csv(CAT / "dr25_tce.csv", low_memory=False)


def stellar() -> pd.DataFrame:
    return pd.read_csv(CAT / "dr25_stellar.csv").drop_duplicates("kepid").set_index("kepid")
