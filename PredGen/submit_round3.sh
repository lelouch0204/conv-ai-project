#!/bin/bash
# Round 3: policy runs on Poisson arrivals, one job per rate.
# Run from the repo root on PACE:
#   bash PredGen/submit_round3.sh
set -euo pipefail
CPUS=8

# rate -> time limit (lower rates replay a longer schedule)
declare -A T=([2]=01:30:00 [4]=01:00:00 [8]=01:00:00)

for RATE in 2 4 8; do
  echo "Poisson rate $RATE: wait / priochange / changegated0.25 / oracle (priority engine, gate 35/32 ms)"
  ARRIVAL=poisson RATES=$RATE PRIORITY=1 GATE_MS=35 GATE_RESUME_MS=32 SAVE_STEPS=1 \
    ARMS=wait,priochange,changegated0.25,oracle \
    sbatch --cpus-per-task=$CPUS --time=${T[$RATE]} PredGen/run_multi_user.sbatch
done

squeue --me
