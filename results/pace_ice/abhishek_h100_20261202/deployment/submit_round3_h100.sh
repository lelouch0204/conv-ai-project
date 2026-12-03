#!/bin/bash
# Round-3 policy runs on another GPU type, one job per rate.
# Run from the repo root on PACE:
#   bash PredGen/submit_round3_gpu.sh l40s 2,4,8
#   bash PredGen/submit_round3_gpu.sh h100 1,4,8,16
# The first argument is the Slurm GPU type (check with: sinfo -p ice-gpu -o "%G").
# The gate is relative to each GPU's measured one-user step time (no GATE_MS).
set -euo pipefail
GPU="${1:?GPU type, e.g. l40s or h100}"
RATES="${2:?comma-separated rates, e.g. 2,4,8}"
CPUS=8

# Drafting arms run in about real time over the schedule, so lower rates
# (longer schedules) need longer jobs.
time_for() {
  case "$1" in
    1) echo 03:00:00 ;;
    2) echo 01:45:00 ;;
    *) echo 01:15:00 ;;
  esac
}

for RATE in ${RATES//,/ }; do
  echo "$GPU, Poisson rate $RATE: wait / priochange / changegated0.25 / oracle"
  ARRIVAL=poisson RATES=$RATE PRIORITY=1 SAVE_STEPS=1 \
    ARMS=wait,priochange,changegated0.25,oracle \
    sbatch --partition=coe-gpu --account=ece --qos=coe-ice --gres=gpu:${GPU}:1 --cpus-per-task=$CPUS --time=$(time_for $RATE) \
      --job-name=predgen-$GPU pace_h100/run_multi_user_h100.sbatch
done

squeue --me
