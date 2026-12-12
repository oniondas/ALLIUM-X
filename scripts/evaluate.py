"""Train the vetter on the dev split, calibrate thresholds on dev negative controls,
and evaluate (dev out-of-fold, and blind if available) against the Kepler pipeline.

usage: python scripts/evaluate.py [--fa 0.01] [--final]
  --final : train on all dev, apply frozen thresholds to the blind split (run once)."""
import sys, json, argparse
sys.path.insert(0, ".")
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from allium.io import ROOT
from allium.match import match
from allium.vet import FEATURES

ap = argparse.ArgumentParser()
ap.add_argument("--fa", type=float, default=0.01)
ap.add_argument("--crmin", type=float, default=7.0)
ap.add_argument("--final", action="store_true")
args = ap.parse_args()

S = pd.read_csv(ROOT / "data/catalogs/sample_bench.csv").set_index("kic")
KB = pd.read_csv(ROOT / "results/kepler_baseline.csv").set_index("kic")
from allium.io import FEATS as FD
from allium.io import RUNS as RD
NEG_SETS = ["inv", "scr1"]

def load(kind):
    p = FD / f"{kind}.parquet"
    if not p.exists():
        return pd.DataFrame()
    d = pd.read_parquet(p)
    d["split"] = S.split.reindex(d.kic).values
    return d

def searched(kind, split):
    ks = [int(p.stem) for p in (RD / kind).glob("*.json")]
    return [k for k in ks if S.split.get(k) == split]

inj = load("inj1")
inj["match"] = [match(r, S.at[r["kic"], "i_period"], S.at[r["kic"], "i_epoch"], S.at[r["kic"], "i_dur"] / 24)
                for r in inj.to_dict("records")]
inj["y"] = (inj["match"] == "exact").astype(int)
neg = pd.concat([load(k) for k in NEG_SETS], ignore_index=True)
neg["y"] = 0

PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_child_samples=20,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
              n_estimators=400, verbose=-1)

def fit(X, y):
    w = np.where(y == 1, (y == 0).sum() / max(1, (y == 1).sum()), 1.0)
    m = lgb.LGBMClassifier(**PARAMS)
    m.fit(X, y, sample_weight=w)
    return m

def oof_scores(dev_inj, dev_neg):
    """5-fold grouped (by star) out-of-fold scores for all dev candidates."""
    tr = pd.concat([dev_inj[dev_inj.y == 1], dev_neg], ignore_index=True)
    allc = pd.concat([dev_inj, dev_neg], ignore_index=True)
    allc["score"] = np.nan
    stars = np.array(sorted(set(allc.kic)))
    rng = np.random.default_rng(0); rng.shuffle(stars)
    fold_of = {k: i % 5 for i, k in enumerate(stars)}
    for f in range(5):
        trm = tr[tr.kic.map(fold_of) != f]
        m = fit(trm[FEATURES].values, trm.y.values)
        te = allc.kic.map(fold_of) == f
        allc.loc[te, "score"] = m.predict_proba(allc.loc[te, FEATURES].values)[:, 1]
    return allc

def star_flags(c, score_col, thr, crmin):
    """per (set, kic): any declared candidate; matched-declared for injections."""
    dec = (c[score_col] >= thr) & (c.cr >= crmin)
    g = c.assign(dec=dec, mdec=dec & (c.get("y", 0) == 1))
    return g.groupby(["set", "kic"]).agg(any_dec=("dec", "any"), rec=("mdec", "any")).reset_index()

def fa_rate(c, kind_list, score_col, thr, crmin, n_searched):
    f = star_flags(c[c.set.isin(kind_list)], score_col, thr, crmin)
    return f.any_dec.sum() / max(1, n_searched)

def calibrate(c, score_col, n_neg, target, crmin):
    """Smallest threshold with star-level FA <= target on negatives: a star is a false alarm if any
    of its candidates has score >= thr (and CR >= crmin).  Exact, via per-star maxima."""
    negc = c[c.set.isin(NEG_SETS) & (c.cr >= crmin)]
    smax = np.sort(negc.groupby(["set", "kic"])[score_col].max().values)[::-1]
    k = int(np.floor(target * n_neg + 1e-9))  # allowed number of false-alarm stars
    if k >= smax.size:
        return -np.inf if smax.size == 0 else float(np.nextafter(smax[-1], -np.inf)) if k > smax.size else -np.inf
    return float(np.nextafter(smax[k], np.inf))


def wilson(k, n, z=1.0):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, c - h, c + h

BINS = [3, 5, 7.1, 8, 9, 10, 12, 15, 20, 30, 60]

def report(c, split, thr_vet, thr_cr, inj_stars, n_neg, tag):
    out = {}
    ci = c[c.set == "inj1"]
    fv = star_flags(ci, "score", thr_vet, args.crmin).set_index("kic")
    fr = star_flags(ci.assign(sc=ci.cr), "sc", thr_cr, 0).set_index("kic")
    d = S.loc[inj_stars].copy()
    d["allium_vet"] = fv.rec.reindex(d.index).fillna(False).astype(bool)
    d["allium_raw"] = fr.rec.reindex(d.index).fillna(False).astype(bool)
    d["tps"] = KB.tps_rec.reindex(d.index).astype(bool)
    d["tps_rv"] = KB.rv_pc.reindex(d.index).astype(bool)
    d["other_vet"] = (fv.any_dec & ~fv.rec).reindex(d.index).fillna(False).astype(bool)
    neg_c = c[c.set.isin(NEG_SETS)]
    fa_v = star_flags(neg_c, "score", thr_vet, args.crmin).any_dec.sum()
    fa_r = star_flags(neg_c.assign(sc=neg_c.cr), "sc", thr_cr, 0).any_dec.sum()
    negk = [k for k in d.index]
    kb_fa = sum(KB.loc[[k for k in NEGSTARS[split][s]], f"{s}_any_pc"].sum() for s in NEG_SETS)
    kb_fa_tce = sum(KB.loc[[k for k in NEGSTARS[split][s]], f"{s}_any_tce"].sum() for s in NEG_SETS)
    lines = [f"### {tag}: {split} split — {len(d)} injections, {n_neg} negative-control light curves"]
    lines.append(f"thresholds: vetter score >= {thr_vet:.4f} (and CR >= {args.crmin}); raw CR >= {thr_cr:.3f}")
    lines.append("")
    lines.append("| method | false-alarm stars / neg. controls | recovery all | strong (Exp MES>=15) | weak (7.1-10) | 10-15 |")
    lines.append("|---|---|---|---|---|---|")
    strong = d.Expected_MES >= 15
    weak = (d.Expected_MES >= 7.1) & (d.Expected_MES < 10)
    mid = (d.Expected_MES >= 10) & (d.Expected_MES < 15)
    def fmt(col, msk):
        p, lo, hi = wilson(d.loc[msk, col].sum(), msk.sum())
        return f"{p:.3f} [{lo:.3f},{hi:.3f}] (n={msk.sum()})"
    fa = {"allium_vet": fa_v, "allium_raw": fa_r, "tps": kb_fa_tce, "tps_rv": kb_fa}
    names = {"allium_vet": "ALLIUM-X (search + vetter)", "allium_raw": "ALLIUM-X search only (CR threshold)",
             "tps": "Kepler TPS (DR25)", "tps_rv": "Kepler TPS + Robovetter (DR25)"}
    for col in ["allium_vet", "allium_raw", "tps", "tps_rv"]:
        p, lo, hi = wilson(fa[col], n_neg)
        lines.append(f"| {names[col]} | {fa[col]}/{n_neg} = {p:.4f} [{lo:.4f},{hi:.4f}] | {fmt(col, d.index == d.index)} | {fmt(col, strong)} | {fmt(col, weak)} | {fmt(col, mid)} |")
    lines.append("")
    lines.append(f"injection stars with a *different* declared candidate (unmatched): {d.other_vet.sum()}")
    tab = d.assign(b=pd.cut(d.Expected_MES, BINS)).groupby("b", observed=True)[["allium_vet", "allium_raw", "tps", "tps_rv"]].mean().round(3)
    tab["n"] = d.assign(b=pd.cut(d.Expected_MES, BINS)).groupby("b", observed=True).size()
    lines.append("")
    lines.append("Recovery vs expected MES:\n")
    lines.append(tab.to_markdown())
    txt = "\n".join(lines)
    print(txt)
    d.to_csv(ROOT / f"results/recovery_{split}_{tag}_fa{args.fa:g}.csv")
    return txt

NEGSTARS = {sp: {s: searched(s, sp) for s in NEG_SETS} for sp in ("dev", "blind")}

dev_inj, dev_neg = inj[inj.split == "dev"], neg[neg.split == "dev"]
n_neg_dev = sum(len(NEGSTARS["dev"][s]) for s in NEG_SETS)
inj_dev_stars = searched("inj1", "dev")
print(f"dev: {len(inj_dev_stars)} injection stars searched, {dev_inj.y.sum()} matched candidates; "
      f"{n_neg_dev} negative-control LCs, {len(dev_neg)} candidates")
c = oof_scores(dev_inj, dev_neg)
thr_vet = calibrate(c, "score", n_neg_dev, args.fa, args.crmin)
thr_cr = calibrate(c.assign(sc=c.cr), "sc", n_neg_dev, args.fa, 0)
txt = report(c, "dev", thr_vet, thr_cr, inj_dev_stars, n_neg_dev, "oof")

if args.final:
    tr = pd.concat([dev_inj[dev_inj.y == 1], dev_neg], ignore_index=True)
    m = fit(tr[FEATURES].values, tr.y.values)
    (ROOT / "models").mkdir(exist_ok=True)
    m.booster_.save_model(str(ROOT / "models/vetter_v4.txt"))
    json.dump({"thr_vet": float(thr_vet), "thr_cr": float(thr_cr), "crmin": args.crmin, "fa_target": args.fa,
               "features": FEATURES}, open(ROOT / f"models/vetter_v4_fa{args.fa:g}.json", "w"), indent=1)
    bl_inj, bl_neg = inj[inj.split == "blind"], neg[neg.split == "blind"]
    cb = pd.concat([bl_inj, bl_neg], ignore_index=True)
    cb["score"] = m.predict_proba(cb[FEATURES].values)[:, 1]
    n_neg_bl = sum(len(NEGSTARS["blind"][s]) for s in NEG_SETS)
    txt2 = report(cb, "blind", thr_vet, thr_cr, searched("inj1", "blind"), n_neg_bl, "final")
    (ROOT / f"results/blind_report_fa{args.fa:g}.md").write_text(txt2)
    imp = pd.Series(m.booster_.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
    print(imp.round(0))
(ROOT / f"results/dev_report_fa{args.fa:g}.md").write_text(txt)
