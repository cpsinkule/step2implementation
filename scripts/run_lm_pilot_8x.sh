#!/usr/bin/env bash
# LM pilot on an 8-GPU node: 10 cells (2 tasks x 5 arms, 1 seed, lr 1e-3),
# one GPU per cell, the two cheap attention cells chained after d1-gdn2.
# Idempotent: rerunning skips completed cells and resumes interrupted ones.
set -uo pipefail
cd "$(dirname "$0")/.."
export STEP2_REQUIRE_CUDA=1
PY="${PYTHON:-python3}"
STEPS="${STEPS:-20000}"
mkdir -p pilot_logs

run() {  # gpu task arm
  CUDA_VISIBLE_DEVICES=$1 $PY scripts/run_lm.py --task "$2" --arms "$3" \
    --steps "$STEPS" --seeds 0 --lrs 1e-3 \
    >> "pilot_logs/${2}_${3}.log" 2>&1
}

( run 0 enwik8 step2-gdn2 )                        &
( run 1 enwik8 step2-mamba2 )                      &
( run 2 enwik8 d1-gdn2;  run 2 enwik8 attn )       &
( run 3 enwik8 d1-mamba2 )                         &
( run 4 mqar   step2-gdn2 )                        &
( run 5 mqar   step2-mamba2 )                      &
( run 6 mqar   d1-gdn2;  run 6 mqar   attn )       &
( run 7 mqar   d1-mamba2 )                         &
wait
echo "PILOT COMPLETE $(date -u +%H:%M)"
