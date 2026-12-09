#!/bin/bash
#SBATCH --job-name=predgen-lmsys
#SBATCH --partition=ice-gpu
#SBATCH --output=PredGen/slurm-lmsys-%j.out
#SBATCH --error=PredGen/slurm-lmsys-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH --time=01:30:00

# Submit from the repo root:
#   sbatch scripts/run_lmsys.sbatch                      # full run, wait + interrupt
#   LIMIT=3 sbatch --time=00:20:00 scripts/run_lmsys.sbatch   # smoke test
#   MODES=wait,draft,interrupt sbatch scripts/run_lmsys.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-/home/hice1/arevinipati3/scratch/conv-ai-predgen}"

MODES="${MODES:-wait,interrupt}"
LIMIT="${LIMIT:-}"
MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
TAG="$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}"
OUT="PredGen/lmsys-${MODES//,/-}${LIMIT:+-n$LIMIT}-${TAG}.jsonl"

module load uv
export HF_HOME="${HF_HOME:-$HOME/scratch/.cache/huggingface}"
export PYTHONUNBUFFERED=1

echo "Host: $(hostname)"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader
echo "Modes: ${MODES}  Limit: ${LIMIT:-all}  Output: ${OUT}"

uv run --no-sync python -m PredGen.benchmark_lmsys \
  --model "${MODEL}" \
  --modes "${MODES}" \
  --output "${OUT}" \
  ${LIMIT:+--limit "$LIMIT"}
