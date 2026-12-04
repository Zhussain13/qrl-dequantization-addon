#!/bin/bash
# Round 3: kernel weights chosen from data (marginal likelihood over interaction-order bands).
#  - CartPole, 3 data regimes x 10 seeds (k_band)
#  - scaling MDP with the PQC teacher (k_band), and a second MDP whose rewards come from a random
#    tanh network (k_deg, k_degb, k_band, k_uni and the PQC itself)
# Resumable: finished runs are skipped. Two parallel lanes.
cd "$(dirname "$0")"; export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p results/fqi results/scaling logs
lane_cartpole() {
  for s in 0 1 2 3 4 5 6 7 8 9; do for r in uniform online offline; do
    f=results/fqi/cartpole_k_band_${r}_s${s}.json
    [ -f "$f" ] || python3 src/fqi.py cartpole k_band $r $s > /dev/null 2>>logs/round3.err
    echo "done cartpole k_band $r $s" >> logs/round3.log
  done; done
}
lane_scaling() {
  python3 src/scaling.py band >> logs/round3_scaling.log 2>>logs/round3.err
  python3 src/scaling.py mlp >> logs/round3_scaling.log 2>>logs/round3.err
  python3 src/scaling.py mlp_pqc >> logs/round3_scaling.log 2>>logs/round3.err
}
lane_cartpole & lane_scaling & wait
echo ALL DONE >> logs/round3.log
