# ALLIUM-X development status · 13 December 2026

The [full development comparison](results/dev_full_v4/README.md) supersedes the partial control results below. The v4 search outputs are collected. Do not restart the historical queues or the paused competitor benchmark. The long-duration and smaller-tree experiments are complete. The primary v4 settings remain unchanged. The blind split is reserved for one evaluation after the model and thresholds are frozen.

## Historical handoff · 12 December 2026

The following worker instructions and counts describe the previous session.


See `README.md` for an overview of the system and `docs/derivations.md` for the maths.

## Where things stand

| Milestone | Status |
|---|---|
| 1 Infrastructure | Done. Data: DR25 INJ1 + observed light curves for 2,400 stars (`scripts/download.py`; cache in `data/lc/`, not in git). Catalogues: `data/catalogs/`, not in git; URLs are in the script headers. |
| 2 Baselines | Done. Kepler TPS and TPS+Robovetter on the same stars: `results/kepler_baseline.csv`. wotan+BLS: `allium/baselines.py`, `scripts/bench_bls.py`. |
| 3 Better algorithms | Search **v4** frozen in `.snap/v4` outside Git. The initial project import contains the matching `allium/` and `scripts/run_batch.py`. See `docs/derivations.md` §4–5 for the v4 changes. |
| 4 Blind verification | **Not yet run.** Dev results below are out-of-fold. The blind split must be evaluated exactly once: `python scripts/evaluate.py --final`. |
| 5 Large-scale discovery | The observed-data search is running on the Azure worker; 417 of 2,400 stars were done at 10:09 UTC. |
| 6 Candidate validation | Not started. `allium/dossier.py` works (tested on KIC 8315313). |

## Search outputs (`results/runs_v4/<set>/<kic>.json`, snapshot committed)

| Set | Split | Count when committed | Target |
|---|---|---|---|
| inj1 | dev | 706 / 706 | done |
| inv | dev | 706 / 706 | done |
| scr1 | dev | about 210 / 706 | running locally |
| inv, scr1 | blind | 0 / 900 each | `scripts/queue_v4.sh` |
| inj1 | blind | 0 / 1694 | `scripts/queue_v4b.sh` |
| obs | all | about 420 / 2400 | Azure worker; `results/azure/` is a copy |

Features: `results/features_v4/{inj1,inv}.parquet` (`scripts/featurize.py <set>`; resumable per star).

## Dev results so far (out-of-fold; 792 negatives = inv dev plus a partial scr1 dev; not final)

Files: `results/dev_report_fa0.01.md` and `results/dev_report_fa0.0013.md`.

**At ~0.9% star-level false-alarm rate:**

| Signal range | ALLIUM-X | Kepler TPS | TPS + Robovetter |
|---|---|---|---|
| Overall | 0.525 | 0.507 (at 5.7% false alarms) | 0.442 (at 0.13% false alarms) |
| Strong (Exp MES ≥ 15) | 0.886 | — | — |
| Weak (7.1–10) | 0.478 | — | — |

**At matched 0.13% (the TPS + Robovetter rate):**

| Signal range | ALLIUM-X | TPS + Robovetter |
|---|---|---|
| Overall | 0.497 | 0.442 |
| Strong | 0.862 | 0.769 |
| Weak | 0.378 | 0.322 |

**Strong signals within the searched duration range (D ≤ 24 h):** ALLIUM-X 0.940, TPS 0.891,
TPS+RV 0.820. Half of the strong misses are injections longer than 24 h on giant stars.

**Compute (`results/bench_bls.csv`, 20 dev stars, single core):** ALLIUM-X 33 CPU-s per star,
wotan + BLS 167 CPU-s per star, i.e. 5.0× less CPU. Raw recovery (top 4) was also higher:
85% vs 55%.

**Gaps:**
- The ≥95% strong-signal target is not met; it reaches 94% when restricted to D ≤ 24 h.
- The +10 pp weak-signal gain at matched false-alarm rate is not met (+5.6 pp).
- The vetter rejects some raw detections: 7 of the 33 strong misses were found but vetoed.

These are the next research targets. Work on **dev only**.

## Running infrastructure (important)

**Current compute layout (12 Dec, 11:30 UTC):** all remaining searches (5,824 star × set jobs) are
split into 10 shards, `assign_<i>.json` in the Azure blob.
- **Kaggle:** private CPU notebooks `dasonion/allium-x-worker-0..6` run shards 0–6. Kaggle allows 5
  CPU sessions at once; shards 5–6 run as GPU sessions, used only for their 4 CPU cores.
  Throughput is about 2 stars/min per notebook, so each shard takes about 5 h.
  - Check: `KAGGLE_API_TOKEN=$kaggle python3 scripts/kaggle_worker.py status`
  - Merge results into `results/runs_v4`: `python3 scripts/kaggle_worker.py pull`
- **Local:** shards 7–9 run via `.cache/assign_local.json` and `scripts/run_assign.py`.
- **Azure:** the VM keeps doing obs (overlapping work is harmless; merges never overwrite).


- **The cloud container restarts when the session is idle**, which kills local background jobs.
  Both queue scripts are resumable: rerun
  `nohup scripts/queue_v4.sh > logs/queue_v4.log 2>&1 &` and
  `nohup scripts/queue_v4b.sh > logs/queue_v4b.log 2>&1 &`.
- **Azure VM `allium-worker`** (Standard_D2s_v4, malaysiawest, resource group `onion-fusion`) is
  running the obs search.
  - Results: `ALLIUM_AZ_LOC=malaysiawest python3 scripts/azure_worker.py pull`.
  - To stop the spend: `python3 scripts/azure_worker.py down`. This deletes only `allium-*`
    resources, never the resource group or the user's own `onion-fusion` VM.
  - There is no server-side auto-shutdown, because the region policy blocks it. A one-shot
    scheduled task in the original session runs `down` at 2026-12-13 04:25 UTC. About $0.1 per
    hour; budget $20.
- **OCI**: the free-tier A1 shape repeatedly returned "Out of host capacity". `scripts/oci_worker.py`
  is ready if capacity appears; jobs go as `"inj1 blind 100000;inv blind 900;scr1 blind 900"`.
- An hourly watchdog scheduled task in the original session restarts queues and pulls results.
  Disable it before transferring control of the queues to avoid duplicate runs.

## Next steps, in order

1. Finish scr1 dev → `python3 scripts/featurize.py scr1` → `python3 scripts/evaluate.py` (dev OOF,
   `--fa 0.01` and `--fa 0.0013`).
2. Optionally improve the vetter on dev only (the features are in `allium/vet.py`). Then freeze
   `allium/vet.py` and `scripts/evaluate.py`.
3. Finish the blind runs → featurize inj1, inv and scr1 again (incremental) →
   `python3 scripts/evaluate.py --final`, **once** → `results/blind_report_fa*.md`.
4. Discovery:
   - apply `models/vetter_v4.txt` to the obs candidates (featurize obs first);
   - cross-match against `data/catalogs/koi_cumulative.csv` and `dr25_tce.csv`;
   - write dossiers with `allium/dossier.py` for the survivors.
   - Report them as **candidates only**: no pixel or centroid tests have been done.
5. Write `docs/REPORT.md` (referenced by the README) with these tables, and add figures with
   `scripts/figures.py`.

## Integrity rules followed so far

- The blind split has not been looked at.
- Every number above comes from a script and file in this repo.
- Nothing has been claimed as a planet.


## Takeover addendum (12 Dec, ~11:40 UTC, written by the original session)

- **Hourly watchdog in the original session: DISABLED.**
- **Azure cost-guard check-in: still scheduled** in the original session for 2026-12-13 04:25 UTC.
  It deletes the `allium-*` Azure resources. To stop the VM earlier from any machine with the
  Azure env vars: `ALLIUM_AZ_LOC=malaysiawest python3 scripts/azure_worker.py down`.
- **Searches are still running and do not need restarting.** The 7 Kaggle notebooks
  `dasonion/allium-x-worker-0..6` hold shards 0–6 of all remaining work: scr1 dev, blind inv/scr1
  (900 each), blind inj1, and obs. They upload `results_kaggle_<i>.tgz` to the Azure blob every
  10 minutes.
- **Shards 7–9 have no notebook.** They were running in the original container, which stops when
  idle. To get them done:
  - `python3 scripts/kaggle_worker.py push 7`, and the same for 8 and 9, as Kaggle sessions free
    up (the limit is 5 CPU sessions; GPU sessions also work, via `push <i> gpu`); or
  - run them locally from `assign_<i>.json` in the blob with `scripts/run_assign.py`.
- **To reconcile results on a new machine:**
  1. `ALLIUM_AZ_LOC=malaysiawest python3 scripts/azure_worker.py sas` rebuilds the gitignored
     `.cache/azure_state.json`.
  2. `KAGGLE_API_TOKEN=$kaggle python3 scripts/kaggle_worker.py pull` merges Kaggle results into
     `results/runs_v4`. For it to work, create `.cache/kaggle_state.json` containing `{"n": 10}`.
  3. `ALLIUM_AZ_LOC=malaysiawest python3 scripts/azure_worker.py pull` fetches the Azure results.
     Copy `results/azure/results/runs_v4/obs/*.json` into `results/runs_v4/obs/` without
     overwriting existing files.
- **Do not recompute the scr1 dev stars.** They are in Kaggle shards 0–6, roughly 60 per shard.
  Pull them instead.
