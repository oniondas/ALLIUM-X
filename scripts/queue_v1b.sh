#!/bin/bash
cd "$(dirname "$0")/.."
export NUMBA_NUM_THREADS=1
while pgrep -f "run_batch.py inj1 dev" > /dev/null; do sleep 30; done
python3 scripts/run_batch.py inj1 dev  100000 4 >> logs/run_inj1_dev.log 2>&1
python3 scripts/run_batch.py inv  dev  100000 4 >> logs/run_inv_dev.log 2>&1
python3 scripts/run_batch.py scr1 dev  100000 4 >> logs/run_scr1_dev.log 2>&1
python3 scripts/run_batch.py inv  blind 600 4 >> logs/run_inv_blind.log 2>&1
python3 scripts/run_batch.py scr1 blind 600 4 >> logs/run_scr1_blind.log 2>&1
python3 scripts/run_batch.py inj1 blind 100000 4 >> logs/run_inj1_blind.log 2>&1
python3 scripts/run_batch.py obs  all  100000 4 >> logs/run_obs.log 2>&1
