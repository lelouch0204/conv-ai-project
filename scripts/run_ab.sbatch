#!/bin/bash
#SBATCH --job-name=predgen-ab
#SBATCH --partition=ice-gpu
#SBATCH --output=PredGen/slurm-ab-%j.out
#SBATCH --error=PredGen/slurm-ab-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH --time=01:30:00

# Submit from the repo root:
#   A_PROMPTS=2 REPS=1 sbatch --time=00:30:00 PredGen/run_ab.sbatch   # smoke
#   sbatch PredGen/run_ab.sbatch                                      # full
#   FULL=1 B_MODES=wait,check_write sbatch --time=02:30:00 PredGen/run_ab.sbatch  # + B answers, ledger

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-/home/hice1/arevinipati3/scratch/conv-ai-predgen}"

A_PROMPTS="${A_PROMPTS:-10}"
REPS="${REPS:-2}"
B_COUNTS="${B_COUNTS:-1,2,4}"
B_MODES="${B_MODES:-check,check_write}"
FULL="${FULL:-}"
SAVE_STEPS="${SAVE_STEPS:-}"
OUT="PredGen/ab${FULL:+-full}-a${A_PROMPTS}-r${REPS}-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}.jsonl"

module load uv
export HF_HOME="${HF_HOME:-$HOME/scratch/.cache/huggingface}"
export PYTHONUNBUFFERED=1

echo "Host: $(hostname)"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader
echo "A prompts: ${A_PROMPTS}  reps: ${REPS}  B counts: ${B_COUNTS}  B modes: ${B_MODES}  Output: ${OUT}"

uv run --no-sync python -m PredGen.ab_interference \
  --a-prompts "${A_PROMPTS}" --reps "${REPS}" \
  --b-counts "${B_COUNTS}" --b-modes "${B_MODES}" \
  --output "${OUT}" ${FULL:+--full} ${SAVE_STEPS:+--save-steps}
