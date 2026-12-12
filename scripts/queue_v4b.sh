#!/bin/bash
# runs after queue_v4.sh: blind injections (frozen .snap/v4)
ROOT=/home/user/ALLIUM-X
while pgrep -f queue_v4.sh >/dev/null; do sleep 60; done
export ALLIUM_ROOT=$ROOT NUMBA_NUM_THREADS=1
cd $ROOT/.snap/v4 && python3 scripts/run_batch.py inj1 blind 100000 4 >> $ROOT/logs/run_v4_inj1_blind.log 2>&1
