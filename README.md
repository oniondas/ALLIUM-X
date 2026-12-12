# ALLIUM-X

**A calibrated, compute-efficient transit search for Kepler and TESS photometry, benchmarked blind against the Kepler DR25 pipeline on identical data.**

> Status: research prototype (search v4). Benchmark numbers are written by the evaluation scripts into
> `results/` and summarised in [`docs/REPORT.md`](docs/REPORT.md). Nothing in this repository is a
> confirmed planet; see "Scientific integrity" below.

## What it does

| Stage | Module | Idea |
|---|---|---|
| Data | `allium/io.py`, `allium/catalogs.py` | Kepler DR25 observed and **INJ1 pixel-level-injected** light curves, KOI/TCE/Robovetter tables and DR25 stellar properties, cached as compact NPZ files. |
| Detector | `allium/whiten.py`, `allium/ses.py` | Multiscale-whitened matched filter (TPS-like, FFT-evaluated) with empirical red-noise calibration. |
| Statistic | `allium/fold.py` | **CR-MES**: a consistency-regularised MES (shrunk Birge ratio plus intrinsic depth scatter) that suppresses single-event false alarms at the cost of one extra additive array. |
| Folding | `allium/fold.py` | 4-array **FFA** for short periods; **exact anchored folding** for long periods (a Cauchy–Schwarz bound limits the trial phases to anchor samples). |
| Search | `allium/search.py` | Stellar-density-aware duration–period coupling, full-resolution refinement, P/2 and P/3 harmonic check, 9 trial durations (1.2–24 h), duration-aware peak picking, leave-one-out robust ranking against few-event false peaks, iterative removal of dominant signals (chunk-local folded-profile subtraction plus per-quarter sinusoid prewhitening for pulsators, rotators and EBs). |
| Controls | `allium/negctl.py` | DR25-style inverted and season-preserving year-scrambled light curves. |
| Vetting | `allium/vet.py`, `scripts/evaluate.py` | 22 light-curve-only diagnostics plus a LightGBM vetter; star-level false-alarm rate calibrated to ≤1% on dev negative controls. |
| Baselines | `scripts/kepler_baseline.py`, `allium/baselines.py` | Kepler TPS and TPS+Robovetter results on the *same stars and same data* from the DR25 tables; wotan biweight + astropy BLS. |

Derivations: [`docs/derivations.md`](docs/derivations.md).

## Benchmark design (pre-registered in `scripts/select_sample.py`)

- 2,400 DR25 INJ1 targets that are not KOI hosts, with ≥3 injected transits, ≥8 quarters of data, and
  expected MES log-uniform in [3, 60].
- Split 30% **dev** (all development and tuning) and 70% **blind** (evaluated once, with frozen
  code and thresholds).
- Negative controls: inverted and scrambled versions of the *observed* light curves of the same stars.
- Recovery means a candidate that matches the injected ephemeris (period within 1%, epoch within half a duration).

## Reproduce

```bash
pip install numpy scipy pandas astropy numba lightgbm scikit-learn wotan pyarrow tabulate
# catalogues (see scripts/ headers for the URLs) go to data/catalogs/
python scripts/select_sample.py 2400
python scripts/download.py data/catalogs/sample_bench.csv inj1 12
python scripts/download.py data/catalogs/sample_bench.csv obs 12
bash scripts/queue_v4.sh; bash scripts/queue_v4b.sh   # searches (resumable, frozen snapshot .snap/v4)
# optional extra machines: scripts/azure_worker.py, scripts/oci_worker.py (blob-based, no inbound access)
for s in inj1 inv scr1; do python scripts/featurize.py $s; done
python scripts/kepler_baseline.py
python scripts/evaluate.py               # dev out-of-fold
python scripts/evaluate.py --final       # once: blind evaluation
```

Cost: about 45–60 CPU-seconds per 4-year Kepler light curve (single core; pulsators with prewhitening
take ~2×). `scripts/run_batch.py` shards by star, so it runs unchanged on larger machines.
`scripts/bench_bls.py` measures the same quantity for the wotan + BLS baseline.

## Scientific integrity

- The blind split is evaluated once, with code and thresholds frozen beforehand.
- Candidates from the observed-data search are only *candidates*. A dossier records the evidence and
  the outstanding false-positive scenarios. Pixel-level centroid tests, which this light-curve-only
  vetter lacks, are required before any claim.
- Every number in the reports is produced by a script in this repository.
