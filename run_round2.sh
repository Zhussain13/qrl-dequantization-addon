#!/bin/bash
# Round 2: a 10x larger optimisation budget for the quantum agents (pqc_1k, pqc_ts_1k), seeds 0-9 for the
# uniform and online regimes and seeds 0-4 offline (where every model stalls), plus seeds 5-9 for the round-1
# CartPole models (10 seeds in total), on 2 parallel workers.
# Resumable: finished runs (results/fqi/*.json) are skipped.
cd "$(dirname "$0")"; export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p results/fqi logs
job() { f=results/fqi/$1_$2_$3_s$4.json; [ -f "$f" ] || python3 src/fqi.py "$@" > /dev/null 2>>logs/round2.err; echo "done $*"; }
export -f job
{
  for s in 0 1 2 3 4 5 6 7 8 9; do for r in uniform online offline; do
    [ $r = offline ] && [ $s -ge 5 ] && continue
    for m in pqc_1k pqc_ts_1k; do echo cartpole $m $r $s; done; done; done
  for s in 5 6 7 8 9; do for r in uniform online offline; do
    for m in pqc pqc_ts k_deg k_uni k_prior0.5 k_ard; do echo cartpole $m $r $s; done; done; done
} | xargs -P 2 -L 1 bash -c 'job "$@"' _
