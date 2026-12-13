"""Group candidates by star for training and threshold calibration."""

import lightgbm as lgb
import numpy as np
import pandas as pd
from .vet import FEATURES

NEG_SETS = ["inv", "scr1"]

PARAMS = dict(
    objective="binary",
    learning_rate=0.05,
    num_leaves=15,
    min_child_samples=20,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    n_estimators=400,
    verbose=-1,
)


def fit(X, y, **options):
    w = np.where(y == 1, (y == 0).sum() / max(1, (y == 1).sum()), 1.0)
    m = lgb.LGBMClassifier(**(PARAMS | options))
    m.fit(X, y, sample_weight=w)
    return m


def oof_scores(dev_inj, dev_neg, seed=0, **options):
    """5-fold grouped (by star) out-of-fold scores for all dev candidates."""
    tr = pd.concat([dev_inj[dev_inj.y == 1], dev_neg], ignore_index=True)
    allc = pd.concat([dev_inj, dev_neg], ignore_index=True)
    allc["score"] = np.nan
    stars = np.array(sorted(set(allc.kic)))
    rng = np.random.default_rng(seed)
    rng.shuffle(stars)
    fold_of = {k: i % 5 for i, k in enumerate(stars)}
    for f in range(5):
        trm = tr[tr.kic.map(fold_of) != f]
        m = fit(trm[FEATURES].values, trm.y.values, **options)
        te = allc.kic.map(fold_of) == f
        assert not set(trm.kic).intersection(allc.loc[te, "kic"])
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
        return (
            -np.inf
            if smax.size == 0
            else float(np.nextafter(smax[-1], -np.inf))
            if k > smax.size
            else -np.inf
        )
    return float(np.nextafter(smax[k], np.inf))
