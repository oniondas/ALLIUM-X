"""Reproduce v4 and compare development experiments without raw curves or blind scoring."""

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from allium.match import match
from allium.validation import calibrate, oof_scores, star_flags
from allium.vet import FEATURES

RESULTS = REPO / "results"
OUT = RESULTS / "dev_full_v4"
KINDS = ("inj1", "inv", "scr1")
N_CONTROL = 1412
SEEDS = range(10)


def candidates(frame, stars):
    """Use the same recovery label as the production evaluator."""
    if not frame.kic.isin(stars.index).all() or not frame["set"].isin(KINDS).all():
        raise ValueError("Only development injections and controls are allowed")
    x = frame[FEATURES].drop(columns="dur_ratio_log")
    assert np.isfinite(x).all().all()
    frame = frame.copy()
    frame["y"] = 0
    inj = frame["set"] == "inj1"
    frame.loc[inj, "y"] = [
        int(match(c, s.i_period, s.i_epoch, s.i_dur / 24) == "exact")
        for c, s in zip(
            frame[inj].to_dict("records"), stars.loc[frame.loc[inj, "kic"]].itertuples()
        )
    ]
    return frame


def measure(c, stars, cut=7, allowed=1):
    threshold = calibrate(c, "score", N_CONTROL, allowed / N_CONTROL, cut)
    flags = star_flags(c, "score", threshold, cut)
    alarms = flags[(flags["set"] != "inj1") & flags.any_dec]
    assert len(alarms) <= allowed
    hit = flags[(flags["set"] == "inj1") & flags.rec].kic
    m = stars.loc[hit, "Expected_MES"]
    return dict(
        cut=cut,
        threshold=threshold,
        flags=len(alarms),
        total=len(hit),
        strong=(m >= 15).sum(),
        weak=((m >= 7.1) & (m < 10)).sum(),
    ), set(hit)


def partitions(c, stars, name, **options):
    inj = c["set"] == "inj1"
    records = []
    for seed in SEEDS:
        scored = oof_scores(c[inj], c[~inj], seed=seed, n_jobs=1, **options)
        row, hit = measure(scored, stars)
        records.append(dict(model=name, seed=seed, **row))
        if seed == 0 and name == "v4":
            reference = pd.read_csv(OUT / "paired_outcomes.csv")
            assert hit == set(reference[reference.matched].kic)
            control = pd.read_csv(OUT / "control_outcomes.csv")
            assert len(control) == N_CONTROL
            predicted = scored[(scored["set"] != "inj1") & (scored.cr >= 7)]
            maxima = predicted.groupby(["set", "kic"]).score.max()
            expected = control.set_index(["set", "kic"]).best_score
            np.testing.assert_allclose(maxima.reindex(expected.index), expected, atol=1e-12, rtol=0)
            for allowed in (1, 14):
                _, hits = measure(scored, stars, allowed=allowed)
                label = "matched" if allowed == 1 else "loose"
                assert hits == set(reference[reference[label]].kic)
            scan = [measure(scored, stars, cut)[0] for cut in (0, 5, 5.5, 6, 6.5, 7, 7.5, 8)]
            pd.DataFrame(scan).to_csv(OUT / "gate_scan.csv", index=False)
    df = pd.DataFrame(records)
    print(name, df[["total", "strong", "weak"]].agg(["min", "mean", "max"]), flush=True)
    return df


def long_report(base, extra, stars):
    curves = pd.read_csv(OUT / "long_curves.csv")
    assert len(extra) == 1212
    assert len(curves) == 846 and curves.kic.isin(stars.index).all()
    assert curves.groupby("kic")["set"].apply(set).eq(set(KINDS)).all()
    keys = ["set", "kic"]
    idx = pd.MultiIndex.from_frame(curves[keys])
    assert idx.is_unique and pd.MultiIndex.from_frame(extra[keys]).isin(idx).all()
    peaks = curves.set_index(keys)[[]]
    peaks["peak"] = extra.groupby(keys).cr.max()
    peaks["matched"] = extra[extra.y == 1].groupby(keys).cr.max()
    peaks.fillna(0).reset_index().to_csv(OUT / "long_template_peaks.csv", index=False)
    generated = set(base[base.y == 1].kic)
    added = extra[(extra.y == 1) & ~extra.kic.isin(generated)]
    print(
        "Additional exact candidates by star",
        added.kic.nunique(),
        "above cut",
        added[added.cr >= 7].kic.nunique(),
    )
    print(
        "Additional control branch flags before vetting",
        (peaks.loc[["inv", "scr1"], "peak"] >= 7).sum(),
    )


def main():
    stars = pd.read_csv(RESULTS / "kepler_baseline.csv").query("split == 'dev'").set_index("kic")
    assert stars.index.is_unique and len(stars) == 706
    frames = []
    for kind in KINDS:
        folder = OUT if kind == "scr1" else RESULTS / "features_v4"
        table = pd.read_parquet(folder / f"{kind}.parquet")
        assert table["set"].eq(kind).all()
        frames.append(table)
    base = candidates(pd.concat(frames, ignore_index=True), stars)
    assert len(base) == 8572
    assert base.groupby("set").kic.nunique().to_dict() == {"inj1": 706, "inv": 705, "scr1": 705}
    baseline = partitions(base, stars, "v4")
    ref = pd.read_csv(OUT / "fold_sensitivity.csv")
    np.testing.assert_array_equal(
        baseline[["total", "strong", "weak"]], ref[["all", "strong", "weak"]]
    )
    extra = candidates(pd.read_parquet(OUT / "long_features.parquet"), stars)
    long_report(base, extra, stars)
    # Rank the two searches separately and allow either branch to flag a star.
    combined = pd.concat([base, extra], ignore_index=True)
    results = [
        baseline,
        partitions(combined, stars, "v4_plus_long"),
        partitions(base, stars, "smaller_trees", num_leaves=7, n_estimators=200),
    ]
    pd.concat(results).to_csv(OUT / "experiments.csv", index=False)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    main()
