#!/bin/bash
# v4 local queue from a frozen snapshot (.snap/v4); resumable. Blind injections and the
# real-data (obs) search run on the Azure worker (scripts/azure_worker.py); if it fails,
# append "inj1 blind 100000" "obs all 100000" here.
ROOT=/home/user/ALLIUM-X
SNAP=$ROOT/.snap/v4
export ALLIUM_ROOT=$ROOT NUMBA_NUM_THREADS=1
cd $SNAP
for job in "inj1 dev 100000" "inv dev 100000" "scr1 dev 100000" "inv blind 900" "scr1 blind 900"; do
  set -- $job
  python3 scripts/run_batch.py $1 $2 $3 4 >> $ROOT/logs/run_v4_$1_$2.log 2>&1
done
