#!/bin/bash
#SBATCH --job-name=early-draft-pilot
#SBATCH --partition=ice-gpu
#SBATCH --output=results/slurm-%j.out
#SBATCH --error=results/slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:h100:1
#SBATCH --time=01:00:00

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-/home/hice1/nparikh44/scratch/conv-ai-project}}"
cd "${PROJECT_DIR}"

GPU_TAG="${GPU_TAG:-l40s}"
DTYPE="${DTYPE:-bfloat16}"
MODEL_NAME="${MODEL_NAME:-microsoft/Phi-4-mini-instruct}"
MODEL_ARGS=(--model_name "${MODEL_NAME}")
if [[ -n "${MODEL_REVISION:-}" ]]; then
  MODEL_ARGS+=(--model_revision "${MODEL_REVISION}")
fi
LOADS="${LOADS:-light,intermediate,heavy}"
LOAD_SCALE="${LOAD_SCALE:-1.0}"
TARGET_TURNS="${TARGET_TURNS:-16}"
WARMUP_TURNS="${WARMUP_TURNS:-4}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-48}"
POLICIES="${POLICIES:-no_draft,fixed_interval,load_reuse_adaptive,reuse_only}"
SEEDS="${SEEDS:-1}"
SPLIT="${SPLIT:-dev}"
DATA_DIR="${DATA_DIR:-}"
OUT_DIR="${OUT_DIR:-results/${GPU_TAG}/run-${SLURM_JOB_ID:-local}}"

PACE_CACHE_ROOT="${PACE_CACHE_ROOT:-${HOME}/scratch/.cache}"
export PATH="$HOME/.local/bin:$PATH"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${PACE_CACHE_ROOT}/${GPU_TAG}}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${PACE_CACHE_ROOT}/uv}"
export HF_HOME="${HF_HOME_OVERRIDE:-${PACE_CACHE_ROOT}/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export VLLM_BATCH_INVARIANT="${VLLM_BATCH_INVARIANT:-0}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
export PYTHONUNBUFFERED=1

mkdir -p results "${OUT_DIR}" "${XDG_CACHE_HOME}" "${UV_CACHE_DIR}" "${HF_HOME}"

echo "Host: $(hostname)"
echo "HF_HOME: ${HF_HOME}"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader

EXTRA_ARGS=(
  --load_scale "${LOAD_SCALE}"
  --max_new_tokens "${MAX_NEW_TOKENS}"
)
if [[ -n "${DATA_DIR}" ]]; then
  EXTRA_ARGS+=(--data_dir "${DATA_DIR}")
fi

uv run --no-sync python scripts/run_experiment.py \
  --mode vllm \
  "${MODEL_ARGS[@]}" \
  --dtype "${DTYPE}" \
  --split "${SPLIT}" \
  --policies "${POLICIES}" \
  --loads "${LOADS}" \
  --seeds "${SEEDS}" \
  --target_turns "${TARGET_TURNS}" \
  --warmup_turns "${WARMUP_TURNS}" \
  "${EXTRA_ARGS[@]}" \
  --output_dir "${OUT_DIR}"

uv run --no-sync python scripts/visualize_run.py "${OUT_DIR}/turns_vllm_${SPLIT}.jsonl" --ascii
