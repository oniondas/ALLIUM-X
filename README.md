# ![ALLIUM-X — Searching for planetary transits in Kepler DR25](docs/transit.svg)

[Try the detector](#try-the-detector) · [Results](#development-results) · [Illustrated report](docs/ALLIUM-X-report.pdf) · [Study guide](docs/ALLIUM-X-study-guide.pdf) · [Math notes](docs/derivations.md)

**How do you tell a series of planetary transits from a single glitch?** ALLIUM-X is a Python pipeline that searches Kepler brightness measurements for repeated dips. It checks whether each orbit contributes evidence and whether the dips have consistent depths.

On **706 development stars**, ALLIUM-X recovered **351** injected signals and Kepler’s Transiting Planet Search (TPS) plus Robovetter recovered **312**. Each flagged one of 792 control light curves. We reserved 1,694 other stars for a single blind evaluation.

## One star, two light curves

NASA added artificial planetary transits to real Kepler data so researchers could test detection methods against a known answer. For [KIC 10224459](results/runs_v4/inj1/10224459.json), the injected period was **5.8839 days**. ALLIUM-X found **5.88391 days**. Both pipelines recovered this signal.

![At the predicted transit time the injected light curve dips by about 350 parts per million. The original measurements stay near zero.](docs/kepler-transit.png)

The faint dots are measurements from 14 quarters of data with the injection. To make the repeated dip visible, we lined up the orbits at the recovered period, removed local trends and took half-hour medians. The mint circles trace a **0.035% drop in brightness**. The gold squares show the same star before injection.

## How the search works

![Four stages of the search. Clean the light curve, score possible dips, align repeated events and vet each candidate.](docs/transit-search.svg)

1. **Prepare the data.** [Normalize each observing quarter](allium/preprocess.py), give gaps zero weight and [reduce correlated noise](allium/whiten.py) on several timescales.
2. **Measure individual dips.** A [matched filter](allium/ses.py) tests nine durations from 1.2 to 24 hours. The [search](allium/search.py) uses stellar density to narrow the plausible orbital periods for each duration.
3. **Line up the orbits.** For each trial period, [folding](allium/fold.py) brings events at the same orbital phase together. Short periods use fast folding. For long periods the search uses promising individual dips as anchors, then refines the period, transit time and duration.
4. **Vet the candidates.** A [LightGBM classifier](scripts/evaluate.py) uses [22 diagnostics](allium/vet.py). These include the difference between odd and even transits, evidence of a secondary eclipse and proximity to data gaps.

### Why one deep dip can be misleading

Suppose we have $n$ equally precise measurements, one for each predicted transit. Let $s_i$ be the signal-to-noise score of dip $i$. The multiple-event statistic (MES) combines them. The scatter statistic $\chi^2$ measures how poorly they agree.

$$
\mathrm{MES}=\frac{\sum_{i=1}^{n}s_i}{\sqrt{n}}
\qquad
\chi^2=\sum_{i=1}^{n}s_i^2-\mathrm{MES}^2
$$

| Four dip scores | MES | Scatter $\chi^2$ | Adjusted score (CR-MES) |
| --- | ---: | ---: | ---: |
| 4, 4, 4, 4 | 8 | 0 | **8.00** |
| 16, 0, 0, 0 | 8 | 192 | **1.76** |

Both rows add up to 16, so dividing by $\sqrt{4}$ gives 8 in both cases. In the second row, removing one measurement erases the entire signal. The consistency-regularized score (CR-MES) penalizes this pattern during the search. At the development cutoff of 7, only the first pattern clears the CR-MES check. The classifier still has to accept it.

<details>
<summary>How the adjusted score falls from 8 to 1.76</summary>

The [scoring function](allium/search.py) allows for some variation in depth between orbits and reduces the influence of scatter estimates based on very few events. With the default settings,

$$
R^2=\frac{\chi^2/(1+0.15^2\,\mathrm{MES}^2/n)+4}{n-1+4}
\qquad
\mathrm{CR\text{-}MES}=\frac{\mathrm{MES}}{\sqrt{\max(1,R^2)}}.
$$

For the outlier, $R^2=(192/1.36+4)/7\approx20.74$, so $8/\sqrt{20.74}\approx1.76$. For four identical dips, $R^2=4/7$ and the score stays at 8. See the [derivation for unequal uncertainties](docs/derivations.md) and the separate check that removes the strongest event.

</details>

## Development results

The [Kepler DR25 injection catalog](https://exoplanetarchive.ipac.caltech.edu/docs/KeplerSimulated.html) estimates each signal’s strength before the search. A higher **expected MES** generally means an easier detection.

![Recovery across ten expected MES ranges. Both pipelines miss all 128 injections in the lowest bin. In the highest bin ALLIUM-X recovers 136 of 138 and Kepler recovers 123.](docs/recovery.png)

| Expected MES | ALLIUM-X | TPS + Robovetter | Gain in percentage points |
| --- | ---: | ---: | ---: |
| Below 7.1 | 3/224 (1.3%) | 1/224 (0.4%) | +0.9 |
| 7.1 to below 10 · weak | 34/90 (37.8%) | 29/90 (32.2%) | +5.6 |
| 10 to below 15 | 64/102 (62.7%) | 59/102 (57.8%) | +4.9 |
| 15 or higher · strong | 250/290 (86.2%) | 223/290 (76.9%) | +9.3 |
| **Overall** | **351/706 (49.7%)** | **312/706 (44.2%)** | **+5.5** |

Both methods recovered 294 injections and missed 337. ALLIUM-X alone recovered 57 and Kepler alone recovered 18, a **net gain of 39**. The advantage varied with signal strength. Kepler recovered one more injection in each of the 7.1–8 and 10–12 bins.

> [!IMPORTANT]
> These are [development results](results/dev_report_fa0.0013.md). We chose the acceptance threshold using the same controls used to report false alarms. One flag in 792 controls for each method gives an observed rate of 0.13% with considerable uncertainty. The blind evaluation is pending.

<details>
<summary>Sample selection, validation and the Kepler comparison</summary>

- **Sample.** We [selected 2,400 stars](scripts/select_sample.py) with at least three injected transits and eight quarters of data, excluding known Kepler Object of Interest hosts. We sampled roughly evenly in log expected MES from 3 to 60. The overall recovery rate depends on that mix.
- **Validation.** We used five folds, keeping each star and its controls together. Each star received a score from a model trained on other stars. The saved comparison required CR-MES ≥ 7 and a classifier score of about 0.953 or higher.
- **Controls.** [Inversion](allium/negctl.py) turns dips into brightenings. Scrambling reorders years while preserving observing seasons. The saved report used 706 inverted and 86 scrambled light curves. A control counts once if any candidate passes. More searches have finished since that snapshot.
- **Recovery.** ALLIUM-X requires a [period match](allium/match.py) within 1% and a transit center within half the longer duration, allowing for whole orbits. The [Kepler baseline](scripts/kepler_baseline.py) counts a planet-candidate disposition for the catalog event associated with the injection.
- **Period ambiguity.** For KIC 11124511, Kepler reported 541.694 days for a 270.8449-day injection. The saved comparison counts that event. Applying the ALLIUM-X period and timing rule to the [saved per-star data](results/recovery_dev_oof_fa0.0013.csv) gives 311 Kepler recoveries instead of 312. The chart and table preserve the original benchmark.

</details>

### Where the search struggles

**Long transits.** Of the 40 strong signals missed, 18 lasted more than 24 hours, the longest duration in the initial grid. Among strong signals lasting up to 24 hours, ALLIUM-X recovered 245/267 (91.8%) and Kepler recovered 219/267 (82.0%). A [looser threshold](results/dev_report_fa0.01.md) raised ALLIUM-X recovery on this subset to 94.0% and flagged 7/792 controls. The goal remains 95% across all strong signals.

**Weak signals.** The gain was five stars out of 90. That falls short of the 10-point target and could change substantially with a few different outcomes.

### Search speed

In a [separate single-threaded test](scripts/bench_bls.py) on 20 stars with expected MES from 7.1 to below 20, ALLIUM-X used **80% less CPU time** on average than wotan detrending followed by Astropy Box Least Squares (BLS). The [timings](results/bench_bls.csv) cover the search alone. They exclude vetting and provide no timing comparison with Kepler TPS.

| Search | Mean CPU seconds per star | First candidate matched |
| --- | ---: | ---: |
| ALLIUM-X | 33.4 | 15/20 |
| wotan + BLS | 166.8 | 8/20 |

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
<summary>Verify the recovery counts and rebuild the figures</summary>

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

To redraw the recovery chart from the [per-star CSV](results/recovery_dev_oof_fa0.0013.csv), install Pandas and Matplotlib in the environment above and run the [figure script](scripts/readme_figures.py).

```bash
python -m pip install pandas matplotlib
python scripts/readme_figures.py
```

Add `--transit` to regenerate the folded light curve when `data/lc/inj1/10224459.npz` and `data/lc/obs/10224459.npz` are available. The script fits a line using measurements 4–10 hours on either side of each transit before folding.

</details>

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
