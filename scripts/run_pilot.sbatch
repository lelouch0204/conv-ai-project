#!/bin/bash
#SBATCH --job-name=early-draft-pilot
#SBATCH --partition=ice-gpu
#SBATCH --output=results/slurm-%j.out
#SBATCH --error=results/slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=00:25:00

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
TARGET_TURNS="${TARGET_TURNS:-16}"
WARMUP_TURNS="${WARMUP_TURNS:-4}"
POLICIES="${POLICIES:-no_draft,fixed_interval,load_reuse_adaptive,reuse_only,stage_aware,stage_aware_reuse}"
SEEDS="${SEEDS:-1}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data/lmsys}"
SPLIT="${SPLIT:-dev}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-48}"
MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-8}"
PREFILL_CHUNK_TOKENS="${PREFILL_CHUNK_TOKENS:-512}"
STAGE_ARGS=(
  --stage_max_background_sequences "${STAGE_MAX_BACKGROUND_SEQUENCES:-2}"
  --stage_prefill_token_budget "${STAGE_PREFILL_TOKEN_BUDGET:-256}"
  --stage_max_decode_step_ms "${STAGE_MAX_DECODE_STEP_MS:-100}"
  --stage_max_decode_slowdown "${STAGE_MAX_DECODE_SLOWDOWN:-0.10}"
  --stage_max_foreground_wait_ms "${STAGE_MAX_FOREGROUND_WAIT_MS:-50}"
  --max_live_context_tokens "${MAX_LIVE_CONTEXT_TOKENS:-32768}"
)
if [[ -n "${STAGE_DECODE_PROFILE:-}" ]]; then
  STAGE_ARGS+=(--stage_decode_profile "${STAGE_DECODE_PROFILE}")
fi
if [[ "${STAGE_NO_ADAPTIVE_BUDGET:-0}" == "1" ]]; then
  STAGE_ARGS+=(--stage_no_adaptive_budget)
fi
if [[ "${STAGE_NO_REUSE_RANKING:-0}" == "1" ]]; then
  STAGE_ARGS+=(--stage_no_reuse_ranking)
fi
OUT_DIR="${OUT_DIR:-results/${GPU_TAG}/run-${SLURM_JOB_ID:-local}}"

PACE_CACHE_ROOT="${PACE_CACHE_ROOT:-${HOME}/scratch/.cache}"
export PATH="$HOME/.local/bin:$PATH"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${PACE_CACHE_ROOT}/${GPU_TAG}}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${PACE_CACHE_ROOT}/uv}"
export HF_HOME="${HF_HOME:-${PACE_CACHE_ROOT}/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export VLLM_BATCH_INVARIANT="${VLLM_BATCH_INVARIANT:-0}"
export PYTHONUNBUFFERED=1

mkdir -p results "${OUT_DIR}" "${XDG_CACHE_HOME}" "${UV_CACHE_DIR}" "${HF_HOME}"

echo "Host: $(hostname)"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader

uv run --no-sync python scripts/run_experiment.py \
  --mode vllm \
  "${MODEL_ARGS[@]}" \
  --dtype "${DTYPE}" \
  --data_dir "${DATA_DIR}" \
  --split "${SPLIT}" \
  --max_new_tokens "${MAX_NEW_TOKENS}" \
  --max_batch_size "${MAX_BATCH_SIZE}" \
  --prefill_chunk_tokens "${PREFILL_CHUNK_TOKENS}" \
  --draft_interval_ms "${DRAFT_INTERVAL_MS:-500}" \
  --draft_budget_tokens "${DRAFT_BUDGET_TOKENS:-20}" \
  "${STAGE_ARGS[@]}" \
  --policies "${POLICIES}" \
  --loads "${LOADS}" \
  --seeds "${SEEDS}" \
  --target_turns "${TARGET_TURNS}" \
  --warmup_turns "${WARMUP_TURNS}" \
  --output_dir "${OUT_DIR}"

uv run --no-sync python scripts/visualize_run.py "${OUT_DIR}/turns_vllm_dev.jsonl" --ascii
