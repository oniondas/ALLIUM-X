# ALLIUM-X

**A Python pipeline for finding planetary transits in Kepler light curves.**

A planet crossing its star blocks a small fraction of the light. A detector glitch can produce a similar dip. ALLIUM-X looks for dips that repeat at regular intervals and checks how much of the evidence comes from a single event.

[Illustrated report · 5 pages](docs/ALLIUM-X-report.pdf) · [Study guide and interview workbook · 28 pages](docs/ALLIUM-X-study-guide.pdf) · [Mathematical notes](docs/derivations.md) · [Try the detector](#try-the-detector)

![ALLIUM-X cleans a light curve, scores individual dips, aligns them at trial periods and checks whether the events agree.](docs/transit-search.svg)

**Development result** — ALLIUM-X recovered 351 of 706 injected signals, compared with 312 for Kepler’s Transiting Planet Search (TPS) plus Robovetter. Each pipeline flagged one of 792 control light curves. The single blind evaluation on 1,694 held-out stars is pending.

## What a recovered transit looks like

For [KIC 10224459](results/runs_v4/inj1/10224459.json), ALLIUM-X found a period of **5.88391 days**. NASA’s injection catalog lists 5.8839 days. Both pipelines recovered this signal.

![Kepler observations folded at 5.88391 days. The injected series dips by roughly 350 parts per million at the transit center. The original series stays near zero.](docs/kepler-transit.png)

We lined up 14 quarters of measurements around the predicted transit times, removed local trends and took the median in each half-hour bin. The green curve shows the artificial transit. At its deepest, the star appears about **0.035% dimmer**. The blue curve shows the same star before injection.

## How the search works

1. **Clean the light curve.** [Preprocessing](allium/preprocess.py) normalizes each observing quarter and gives missing samples zero weight. [Whitening](allium/whiten.py) reduces correlated noise on several timescales.
2. **Score individual dips.** A [matched filter](allium/ses.py) tests nine transit durations from 1.2 to 24 hours. The [search](allium/search.py) uses stellar density to narrow the range of plausible orbital periods for each duration.
3. **Find a period.** [Folding](allium/fold.py) lines up events that would recur at the same point in each orbit. The search uses fast folding for short periods and tests alignments anchored on promising dips for long periods. It then refines the period, transit time and duration.
4. **Check the evidence.** The consistency-regularized multiple-event statistic (CR-MES) penalizes dips with inconsistent depths. A [LightGBM classifier](scripts/evaluate.py) scores [22 diagnostics](allium/vet.py), including odd–even depth differences, secondary dips and proximity to data gaps.

### Why check consistency?

Imagine four equally precise measurements. The usual combined score adds their individual scores and divides by the square root of the number of events.

| Individual scores | Combined score | After removing the strongest event |
| --- | ---: | --- |
| 3, 3, 3, 3 | 12 / √4 = 6 | Three dips remain |
| 12, 0, 0, 0 | 12 / √4 = 6 | All evidence disappears |

Both patterns start with the same score. For long periods, where only a few transits may be visible, ALLIUM-X also checks what remains after removing the strongest event. The [derivations](docs/derivations.md) cover the general case with unequal uncertainties.

## Development benchmark

NASA’s [Kepler DR25 injection experiment](https://exoplanetarchive.ipac.caltech.edu/docs/KeplerSimulated.html) added artificial transits to real observations. We know when each transit should occur, so we can count how often a search recovers it. The catalog’s **expected multiple-event statistic (MES)** estimates signal strength across all transits. Higher values generally mean an easier detection.

| Expected MES | ALLIUM-X | Kepler TPS + Robovetter | Difference |
| --- | ---: | ---: | ---: |
| **All development stars** | **351/706 (49.7%)** | **312/706 (44.2%)** | **+5.5 points** |
| Below 7.1 | 3/224 (1.3%) | 1/224 (0.4%) | +0.9 points |
| 7.1 to below 10 · weak | 34/90 (37.8%) | 29/90 (32.2%) | +5.6 points |
| 10 to below 15 | 64/102 (62.7%) | 59/102 (57.8%) | +4.9 points |
| 15 or higher · strong | 250/290 (86.2%) | 223/290 (76.9%) | +9.3 points |

Both methods recovered 294 injections and missed 337. ALLIUM-X alone recovered 57 and Kepler alone recovered 18, for a **net gain of 39 recoveries**. [View the per-star data](results/recovery_dev_oof_fa0.0013.csv) or [read the full comparison](results/dev_report_fa0.0013.md).

### How to interpret the numbers

- **Sample.** We [selected 2,400 stars](scripts/select_sample.py) with at least three injected transits and eight quarters of data, excluding known Kepler Object of Interest hosts. We sampled roughly evenly in log expected MES from 3 to 60. The overall rate depends on that mix.
- **Recovery.** An accepted ALLIUM-X candidate must [match the injected period](allium/match.py) within 1% and the transit center within half the longer duration, allowing for whole orbits. The [Kepler comparison](scripts/kepler_baseline.py) uses the DR25 recovery record and the corresponding Robovetter planet-candidate classification.
- **Validation.** We used five folds, keeping each star and its controls together. Each star received a score from a model trained on other stars. We then chose the acceptance threshold using the development controls. The saved run required CR-MES ≥ 7 and a classifier score of about 0.953 or higher.
- **False alarms.** This saved comparison includes 706 inverted and 86 year-scrambled [control light curves](allium/negctl.py). A control counts once if any candidate passes. **One flag in 792 (0.13%)** for each method leaves considerable uncertainty about the rate on new stars. The repository includes later search outputs, so rerunning the calibration can change these numbers.

### Where the search struggles

The strong-signal recovery target is 95%. Of the 40 strong signals missed, **18 lasted more than 24 hours, the longest duration in the initial search grid**. For strong signals lasting up to 24 hours, ALLIUM-X recovered 245/267 (91.8%) and Kepler recovered 219/267 (82.0%). At a [looser threshold](results/dev_report_fa0.01.md), ALLIUM-X reached 94.0% on that subset while flagging 7/792 controls.

The weak-signal gain was five stars out of 90. The sample is small, and the 5.6-point improvement falls short of the 10-point target.

### Search speed

In a [separate single-threaded test](scripts/bench_bls.py) on 20 development stars, ALLIUM-X used **about 80% less CPU time** than wotan detrending followed by Astropy Box Least Squares (BLS). This comparison excludes vetting. It measures a different baseline from the Kepler recovery study above.

| Search | Mean CPU seconds per star | First candidate matched |
| --- | ---: | ---: |
| ALLIUM-X | 33.4 | 15/20 |
| wotan + BLS | 166.8 | 8/20 |

[Inspect the individual timings](results/bench_bls.csv)

## Check the results locally

Run this from the repository root with Python 3. It reads the saved development CSV using only the standard library.

```bash
python3 - <<'PY'
import csv
from collections import Counter

with open("results/recovery_dev_oof_fa0.0013.csv", newline="") as f:
    rows = list(csv.DictReader(f))
assert all(row["split"] == "dev" for row in rows)
pairs = Counter((r["allium_vet"] == "True", r["tps_rv"] == "True") for r in rows)
both = pairs[True, True]
print("Stars:", len(rows))
print("ALLIUM-X:", both + pairs[True, False])
print("Kepler + Robovetter:", both + pairs[False, True])
PY
```

## Try the detector

From the repository root, use Python 3.12 and a virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy astropy numba
```

This example adds a transit every 3.25 days to simulated noise. It runs the search without downloading Kepler data or training the classifier.

```python
import numpy as np
from allium.match import match
from allium.preprocess import KEPLER_DT
from allium.search import search_star

period, epoch, duration = 3.25, 1.2, 0.12  # days
time = np.arange(2500) * KEPLER_DT
phase = (time - epoch + period / 2) % period - period / 2
flux = 1 + np.random.default_rng(42).normal(0, 0.0005, time.size)
flux[np.abs(phase) < duration / 2] -= 0.006
lc = dict(time=time, flux=flux, quarter=np.zeros(time.size, dtype=int),
          quality=np.zeros(time.size, dtype=int))

candidate = next(c for c in search_star(lc)
                 if match(c, period, epoch, duration) == "exact")
print(f"Recovered {candidate['P']:.4f} days")
```

In our test the detector printed `Recovered 3.2506 days`. Small numerical differences are possible. The first run can take longer while Numba compiles the search.

<details>
<summary>Working with the full development sample</summary>

Use a separate checkout for a fresh run. Install the additional dependencies in the same environment.

```bash
python -m pip install pandas lightgbm scikit-learn wotan pyarrow tabulate
```

Raw light curves and input catalogs are external. The [catalog readers](allium/catalogs.py) and [sample selection script](scripts/select_sample.py) expect the following files under `data/catalogs/`.

- [NASA DR25 injection data](https://exoplanetarchive.ipac.caltech.edu/docs/KeplerSimulated.html) in `kplr_dr25_inj1_plti.txt` and a prepared `inj1_lc_urls.parquet` with one row per `kic` and pipe-separated quarter URLs in `urls`.
- `koi_cumulative.csv` with `kepid` and `dr25_stellar.csv` with `kepid` and `dens`.

Use the original `data/catalogs/sample_bench.csv` if available. Otherwise, `python scripts/select_sample.py 2400` generates it from the catalogs. Check the selected IDs and split against the [saved Kepler baseline](results/kepler_baseline.csv) before comparing runs. These commands use separate search and feature directories and select development stars only.

```bash
export ALLIUM_ROOT="$PWD"
export ALLIUM_RUNS=runs_dev_local
export ALLIUM_FEATS=features_dev_local
python scripts/download.py data/catalogs/sample_bench.csv inj1 4 dev
python scripts/download.py data/catalogs/sample_bench.csv obs 4 dev
for dataset in inj1 inv scr1
do
    python scripts/run_batch.py "$dataset" dev 706 4
    python scripts/featurize.py "$dataset" 4
done
```

Check for missing quarters, search errors and incomplete features before running `python scripts/evaluate.py --fa 0.0013`. It writes into `results/` and can replace the saved development report. Completing the scrambled controls changes the calibration sample, so a fresh run can give different results.

</details>

## What comes next

Finish the scrambled controls, test longer durations on development stars, then freeze the search and thresholds before the single blind evaluation. A candidate in the original observations still needs catalog checks and pixel-level follow-up. **This project makes no planet discovery claim.**
