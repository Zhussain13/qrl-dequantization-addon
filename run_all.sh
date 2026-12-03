#!/bin/bash
# Reproduces every experiment in this repository (2 parallel workers, a few hours on a laptop CPU).
# Per-run results: results/fqi/<env>_<model>_<regime>_s<seed>.json
cd "$(dirname "$0")"; export PYTHONPATH=src
mkdir -p results/fqi logs
job() { f=results/fqi/$1_$2_$3_s$4.json; [ -f "$f" ] || python src/fqi.py "$@" > /dev/null; echo "done $*"; }
export -f job
SEEDS="0 1 2 3 4"
{
  # quantum agents first (the oracle kernel reuses their trained encoding scalings)
  for r in uniform offline online; do for s in $SEEDS; do echo cartpole pqc_ts $r $s; done; done
  for r in uniform offline online; do for m in pqc k_deg k_uni k_prior0.5 k_ard; do for s in $SEEDS; do echo cartpole $m $r $s; done; done; done
  for e in frozenlake frozenlake_slip; do for m in pqc k_deg; do for r in uniform online; do for s in $SEEDS; do echo $e $m $r $s; done; done; done; done
} | xargs -P 2 -L 1 bash -c 'job "$@"' _
for r in uniform offline online; do for s in $SEEDS; do echo cartpole k_oracle $r $s; done; done | xargs -P 2 -L 1 bash -c 'job "$@"' _
python src/realizability.py > logs/realizability.log
python src/analyze.py
