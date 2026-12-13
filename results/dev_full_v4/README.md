# ALLIUM-X v4 · Full development comparison

**13 December 2026** · Kepler DR25 · Five-fold out-of-fold predictions grouped by star

The comparison covers 706 development stars, each with one injected signal, one inverted control and one year-scrambled control. Both pipelines flagged **1 of 1,412 controls (0.071%)**. ALLIUM-X recovered 35 more injections overall. The blind evaluation remains pending.

| Injected signals | ALLIUM-X | Kepler TPS + Robovetter | Difference |
| --- | ---: | ---: | ---: |
| Overall | 347/706 (49.2%) | 312/706 (44.2%) | +5.0 points |
| Strong, expected MES ≥ 15 | 250/290 (86.2%) | 223/290 (76.9%) | +9.3 points |
| Weak, 7.1 ≤ expected MES < 10 | 34/90 (37.8%) | 29/90 (32.2%) | +5.6 points |

Both recovered 294 injections. ALLIUM-X alone recovered 53 and Kepler alone recovered 18. Both missed 341. The [per-star table](paired_outcomes.csv) also includes a comparison applying ALLIUM-X's period and epoch criteria to the Kepler candidates. KIC 11124511 has a double-period match, so this stricter definition gives 311 Kepler recoveries. The main analysis retains the original catalog convention.

## What changed

The earlier calibration used 706 inverted and 86 scrambled controls. Adding the other 620 scrambled curves and refitting reduced recovery from 351 to 347. Seven previous recoveries were lost and three were gained. The maximum rate of 0.13% allows only one flag in the full sample. The [matched run](dev_report_fa0.0013.md) required CR-MES ≥ 7 and classifier score ≥ 0.9607775839022108. Each method flagged a different inverted control. Neither flagged a scrambled control. Four injection stars had an accepted candidate at a different ephemeris and did not count as recoveries.

The [1% run](dev_report_fa0.01.md) accepted 367/706 signals and flagged 14/1,412 controls. Its higher recovery comes at a higher false-alarm rate. See [all tested cutoffs](thresholds.csv).

## How reliable is the lead?

Across [ten five-fold partitions](fold_sensitivity.csv) with one allowed flag each, ALLIUM-X recovered 336–354 injections (47.6–50.1%). The original seed 0 remains the primary result. The runs reuse the same stars and cannot substitute for independent validation. Weak recoveries varied from 30 to 35 against Kepler’s 29. There were just eight weak recoveries unique to ALLIUM-X and three unique to Kepler.

Each model scored stars excluded from its training folds. The threshold was chosen on the pooled development controls, and two controls share each underlying star. One flag per method is too little evidence to establish equal false-alarm rates on new stars. The evaluator's bracketed intervals use z = 1 and omit calibration uncertainty.

## Where signals are lost

| Stage | Overall | Strong | Weak |
| --- | ---: | ---: | ---: |
| Exact candidate generated | 423 | 264 | 65 |
| Candidate passed CR-MES ≥ 7 | 392 | 263 | 50 |
| Candidate also passed the classifier | 347 | 250 | 34 |

Reaching 95% strong recovery requires 276 of 290. The original search produced only 264 matching candidates, which caps recovery at 91.0% even with perfect vetting. A ten-point advantage over Kepler on weak signals requires 38 of 90. The classifier accepts 34 of the 50 weak matches that pass the consistency check.

## Development experiments

**Keep v4 as the reference.** Both alternatives gain three recoveries overall on the original split, and both lose strong signals. Every row below uses the same development stars, with a threshold fitted separately to allow one control flag. The last column is the mean number recovered across ten grouped five-fold partitions, including the original partition.

| Model | Overall / 706 | Strong / 290 | Weak / 90 | Ten-partition mean / 706 |
| --- | ---: | ---: | ---: | ---: |
| v4 | 347 | 250 | 34 | 344.7 |
| v4 plus longer templates | 350 | 249 | 34 | 347.4 |
| Smaller trees | 350 | 248 | 36 | 344.1 |

**Longer templates.** We added a separate search with coarse durations of 32, 44, 60 and 82 hours. We applied the same orbital period and density limits as v4. For eligibility we used a conservative upper period bound of 750 days. The search used each curve’s actual time span. This selected [282 stars](long_curves.csv) without using their injection periods or durations. We searched each injection and both controls, including curves with no resulting candidates.

The 846 searches returned 1,212 candidates. Six stars acquired an [exact match](long_template_peaks.csv) that v4 lacked, including one strong and zero weak injections. Five passed CR-MES ≥ 7. Of 564 control curves, 96 crossed that cut before vetting. We pooled the two candidate lists, retrained the classifier and counted each curve once if either search passed. The classifier and threshold changed, so the net gain also includes changes to existing candidates.

**Weak signals.** [Lowering the consistency cutoff](gate_scan.csv) from 7 to 6.5, 6, 5.5, 5 or 0 left all recovery counts unchanged after recalibration. We also tested 200 trees with up to seven leaves each in place of 400 trees with up to 15 leaves. Weak recovery rose to 36 on the original partition and ranged from 31 to 37 across [all ten partitions](experiments.csv). Neither experiment met both targets.

## Why a wider search alone may fall short

For the 26 strong and 25 weak signals missing from v4’s candidate list, we supplied the [known injection period, epoch and duration](miss_diagnostics.csv) directly to the filter. Only five strong and two weak cases had three usable events and CR-MES ≥ 7 with the default whitening. Across these same cases, power-spectrum whitening gave three and two, and local trend fitting gave three and three. These diagnostic scores use the answers and never enter training or reported recovery counts.

Of the 15 missed strong signals longer than 24 hours, 13 exceeded even the new 82-hour coarse grid. The next tests should check signal attenuation during preprocessing and why the search drops candidates that score well at their known transit times. Freeze one configuration before the single held-out evaluation.

## Reproduction

From the repository root with Python 3.12, run the following commands in a virtual environment.

```bash
python -m pip install -r results/dev_full_v4/requirements.txt
python -m unittest discover -s tests
python scripts/dev_validation.py
```

The [validation script](../../scripts/dev_validation.py) reads the saved injection and inverted features from `results/features_v4`, plus [scrambled](scr1.parquet) and [long-duration](long_features.parquet) features in this directory. It verifies the original star-level recovery decisions, control scores and fold counts. It recreates the cutoff scan, long-template peak table and experiment scores without raw curves. The saved feature tables define this analysis snapshot. The repository’s raw search folders contain partial exports from different workers.

To rerun the raw experiments, set `ALLIUM_ROOT` to a directory containing the [development light-curve cache and stellar catalog](../../README.md#try-the-detector). Run `python scripts/dev_long.py` for the long-duration candidate tables and `python scripts/dev_misses.py` for the known-time diagnostic. Then rerun the validation script. The long search resumes from `$ALLIUM_ROOT/results/long_dev`. Use a fresh cache if the search settings change.

## Coverage

All 2,118 development search files passed integrity checks. Each of the 8,572 candidate records matched a feature row by star, period, epoch and duration. One control in each control set produced no candidates and remains in the denominator. Missing stellar density affected the duration-ratio feature on seven injection stars, seven inverted controls and six scrambled controls. LightGBM handled those values as missing. [Control outcomes](control_outcomes.csv) and [stage counts](summary.csv) are included.
