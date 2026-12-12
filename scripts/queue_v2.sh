#!/bin/bash
# v2 benchmark + discovery queue, run from a frozen code snapshot (.snap/v2); resumable.
ROOT=/home/user/ALLIUM-X
SNAP=$ROOT/.snap/v2
export ALLIUM_ROOT=$ROOT NUMBA_NUM_THREADS=1
cd $SNAP
for job in "inj1 dev 100000" "inv dev 100000" "scr1 dev 100000" "inv blind 600" "scr1 blind 600" "inj1 blind 100000" "obs all 100000"; do
  set -- $job
  python3 scripts/run_batch.py $1 $2 $3 4 >> $ROOT/logs/run_v2_$1_$2.log 2>&1
done
