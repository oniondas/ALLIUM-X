![ALLIUM-X — Transit detection in Kepler light curves](docs/transit.svg)

<p align="center">
  <a href="#development-results">Results</a> &nbsp; · &nbsp;
  <a href="#how-the-search-works">Method</a> &nbsp; · &nbsp;
  <a href="#try-the-detector">Quick start</a> &nbsp; · &nbsp;
  <a href="docs/derivations.md">Derivations</a>
</p>

**ALLIUM-X** searches Kepler light curves for the small, periodic dips in brightness caused by a planet crossing its star. The Python pipeline checks how consistently those dips recur across orbits, reducing the influence of isolated glitches.

On 706 development stars, ALLIUM-X recovered **49.2%** of injected signals. Kepler’s Transiting Planet Search (TPS) plus Robovetter recovered **44.2%**. Each flagged one of 1,412 control light curves in the [full development comparison](results/dev_full_v4/README.md). A single blind evaluation on 1,694 held-out stars is pending.

## A transit every 5.88 days

NASA added artificial transits to real Kepler observations so researchers could test detection methods against a known answer. For [KIC 10224459](results/runs_v4/inj1/10224459.json), the catalog period was **5.8839 days**. ALLIUM-X measured **5.88391 days**.

![The injected light curve dips by 350 parts per million near the predicted transit center. The original observations stay near zero.](docs/kepler-transit.png)

Each blue dot is a brightness measurement. We removed local trends, aligned 14 quarters of observations by orbital phase and calculated half-hour medians. The blue curve shows a **0.035% drop in brightness** at mid-transit. The amber curve shows the original observations.

## How the search works

![The four stages of ALLIUM-X. Clean the light curve, score possible dips, fold events across orbits and vet candidates.](docs/transit-search.svg)

The [matched filter](allium/ses.py) tests dips lasting 1.2 to 24 hours. [Stellar density](allium/search.py) narrows the range of plausible orbital periods for each duration. [Folding](allium/fold.py) then aligns observations taken at the same point in successive orbits.

Short periods use fast folding. For long periods, the search uses individual dips as anchors to identify promising alignments. A [LightGBM classifier](scripts/evaluate.py) checks [22 features](allium/vet.py), including differences between odd and even transits, secondary eclipses and proximity to gaps in the data.

### Distinguishing repeated dips from an outlier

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

Both patterns score 8 initially. In the second row, removing a single event erases all the evidence. The consistency-regularized score (CR-MES) drops to 1.76, below the development cutoff of 7. Only the first pattern clears this check.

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
| Below 7.1 | 1/224 (0.4%) | 1/224 (0.4%) | 0.0 |
| 7.1 to below 10 · weak | 34/90 (37.8%) | 29/90 (32.2%) | +5.6 |
| 10 to below 15 | 62/102 (60.8%) | 59/102 (57.8%) | +2.9 |
| 15 or higher · strong | 250/290 (86.2%) | 223/290 (76.9%) | +9.3 |
| **Overall** | **347/706 (49.2%)** | **312/706 (44.2%)** | **+5.0** |

Both methods recovered 294 injections and missed 341. ALLIUM-X alone recovered 53 and Kepler alone recovered 18, a **net gain of 35**. The advantage varied with signal strength. Kepler recovered one more injection in the 7.1–8 bin and three more in the 10–12 bin.

**False alarms.** Both methods flagged 1/1,412 control curves (0.071%) in the [saved benchmark](results/dev_full_v4/dev_report_fa0.0013.md). We used these controls to set the threshold. One flag leaves considerable uncertainty about performance on new stars.

<details>
<summary>Sample selection, validation and the Kepler comparison</summary>

- **Sample.** We [selected 2,400 stars](scripts/select_sample.py) with at least three injected transits and eight quarters of data, excluding known Kepler Object of Interest hosts. We sampled roughly evenly in log expected MES from 3 to 60. The overall recovery rate depends on that mix.
- **Validation.** We used five folds, keeping each star and its controls together. Each star received a score from a model trained on other stars. The saved comparison required CR-MES ≥ 7 and a classifier score of about 0.961 or higher.
- **Controls.** [Inversion](allium/negctl.py) turns dips into brightenings. Scrambling reorders years while preserving observing seasons. The saved report used 706 inverted and 706 scrambled light curves. A control counts once if any candidate passes.
- **Recovery.** ALLIUM-X requires a [period match](allium/match.py) within 1% and a transit center within half the longer duration, allowing for whole orbits. The [Kepler baseline](scripts/kepler_baseline.py) counts a planet-candidate disposition for the catalog event associated with the injection.
- **Period ambiguity.** For KIC 11124511, Kepler reported 541.694 days for a 270.8449-day injection. The saved comparison counts that event. Applying the ALLIUM-X period and timing rule to the [saved per-star data](results/dev_full_v4/recovery_dev_oof_fa0.0013.csv) gives 311 Kepler recoveries instead of 312. The chart and table use the Kepler catalog convention.

</details>

### Where the search struggles

**Long transits.** Of the 40 strong signals missed, 18 lasted more than 24 hours, the longest duration in the initial grid. Among strong signals lasting up to 24 hours, ALLIUM-X recovered 245/267 (91.8%) and Kepler recovered 219/267 (82.0%). A [looser threshold](results/dev_full_v4/dev_report_fa0.01.md) raised ALLIUM-X recovery on this subset to 92.9% and flagged 14/1,412 controls. The goal remains 95% across all strong signals.

**Weak signals.** The gain was five stars out of 90. That falls short of the 10-point target and could change substantially with a few different outcomes.

### What we tested next

On the original development split, adding 32–82 hour templates increased total recovery from 347 to 350 but reduced strong recovery from 250 to 249. A smaller classifier recovered 36 weak signals instead of 34 and lost two strong ones. Lowering the consistency cutoff alone made no difference. We kept v4 as the reference. See the [experiments across ten star partitions](results/dev_full_v4/README.md#development-experiments) and [reproduction instructions](results/dev_full_v4/README.md#reproduction).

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

with open("results/dev_full_v4/recovery_dev_oof_fa0.0013.csv", newline="") as f:
    rows = list(csv.DictReader(f))
assert all(row["split"] == "dev" for row in rows)
pairs = Counter((r["allium_vet"] == "True", r["tps_rv"] == "True") for r in rows)
both = pairs[True, True]
print("Stars:", len(rows))
print("ALLIUM-X:", both + pairs[True, False])
print("Kepler + Robovetter:", both + pairs[False, True])
PY
```

To redraw the recovery chart from the [per-star CSV](results/dev_full_v4/recovery_dev_oof_fa0.0013.csv), install Pandas and Matplotlib in the environment above and run the [figure script](scripts/readme_figures.py).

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

Check for missing quarters, search errors and incomplete features before running `python scripts/evaluate.py --fa 0.0013`. It writes into `results/` and can replace the saved development report. To repeat the development experiments from the saved features, follow the [validation instructions](results/dev_full_v4/README.md).

</details>

## Next steps

Investigate the strong signals still missed at the candidate generation stage. Freeze the search, classifier and decision thresholds before the single blind evaluation.

Signals in the original observations require catalog checks and pixel-level follow-up. **No planet discovery is claimed.**
