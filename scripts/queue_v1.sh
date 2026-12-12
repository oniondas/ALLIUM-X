#!/bin/bash
# v1 benchmark + discovery queue (resumable: re-running skips finished stars)
cd "$(dirname "$0")/.."
export NUMBA_NUM_THREADS=1
mkdir -p logs
python3 scripts/run_batch.py inj1 dev  100000 4 >> logs/run_inj1_dev.log 2>&1
python3 scripts/run_batch.py inv  dev  100000 4 >> logs/run_inv_dev.log 2>&1
python3 scripts/run_batch.py scr1 dev  100000 4 >> logs/run_scr1_dev.log 2>&1
python3 scripts/run_batch.py inj1 blind 100000 4 >> logs/run_inj1_blind.log 2>&1
python3 scripts/run_batch.py inv  blind 800 4 >> logs/run_inv_blind.log 2>&1
python3 scripts/run_batch.py scr1 blind 800 4 >> logs/run_scr1_blind.log 2>&1
python3 scripts/run_batch.py obs  all  100000 4 >> logs/run_obs.log 2>&1
