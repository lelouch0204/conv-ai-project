#!/bin/bash
#SBATCH --job-name=predgen-multi
#SBATCH --partition=ice-gpu
#SBATCH --output=PredGen/slurm-multi-%j.out
#SBATCH --error=PredGen/slurm-multi-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH --time=02:00:00

# Submit from the repo root:
#   LIMIT=8 USERS=1,2 sbatch --time=00:30:00 PredGen/run_multi_user.sbatch   # smoke
#   sbatch PredGen/run_multi_user.sbatch                                     # sweep
#   ARMS=wait,interrupt,wait+interrupt sbatch PredGen/run_multi_user.sbatch  # + mixed arm
#   ARRIVAL=poisson RATES=2,4,8 sbatch PredGen/run_multi_user.sbatch           # Poisson sweep
#   ARRIVAL=poisson ARMS=wait,interrupt,gated0,gated0.25,gated0.5 sbatch PredGen/run_multi_user.sbatch
#   ARRIVAL=poisson PRIORITY=1 ARMS=wait,interrupt,prio,priogated0.25 sbatch PredGen/run_multi_user.sbatch
#   (also: GATE_MS, GATE_RESUME_MS, GATE_WINDOW_S, MAX_BATCHED_TOKENS)

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-/home/hice1/arevinipati3/scratch/conv-ai-predgen}"

USERS="${USERS:-1,2,4,8}"
ARMS="${ARMS:-wait,interrupt}"
LIMIT="${LIMIT:-}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
MAX_INPUT_SECONDS="${MAX_INPUT_SECONDS:-60}"
MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
ARRIVAL="${ARRIVAL:-closed}"
RATES="${RATES:-2,4,8}"
TURNS_PER_CONV="${TURNS_PER_CONV:-3}"
PRIORITY="${PRIORITY:-}"
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-}"
GATE_MS="${GATE_MS:-}"            # empty: relative to this GPU's one-user step time
GATE_RESUME_MS="${GATE_RESUME_MS:-}"
GATE_WINDOW_S="${GATE_WINDOW_S:-0.5}"
SAVE_STEPS="${SAVE_STEPS:-}"
SEED="${SEED:-0}"
TAG="$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}"
if [ "${ARRIVAL}" = "poisson" ]; then LOAD="poisson-r${RATES//,/-}"; else LOAD="u${USERS//,/-}"; fi
GPU_TAG="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr -cs 'A-Za-z0-9' '_' | sed 's/_$//')"
OUT="PredGen/multi-${GPU_TAG}-${LOAD}-s${SEED}${PRIORITY:+-prio}${MAX_BATCHED_TOKENS:+-b$MAX_BATCHED_TOKENS}${LIMIT:+-n$LIMIT}-${TAG}.jsonl"

module load python/3.12.5
export PATH="$HOME/scratch/.tools/conv-ai-uv/bin:$PATH"
export UV_PROJECT_ENVIRONMENT="$HOME/scratch/conv-ai-stage-aware-20261201/.venv"
export HF_HUB_OFFLINE=1 VLLM_BATCH_INVARIANT=0
stage_run_dir="$PWD/pace_h100/job-${SLURM_JOB_ID}"
mkdir -p "$stage_run_dir"
git rev-parse HEAD > "$stage_run_dir/code_commit.txt"
git status --short > "$stage_run_dir/git_status.txt"
scontrol show job "$SLURM_JOB_ID" > "$stage_run_dir/slurm_job.txt"
stage_gpu_uuid="$(nvidia-smi --query-gpu=uuid --format=csv,noheader)"
if [[ "$stage_gpu_uuid" != GPU-* || "$stage_gpu_uuid" == *$'\n'* ]]; then
  echo "Expected exactly one allocated GPU UUID" >&2; exit 2
fi
export CUDA_VISIBLE_DEVICES="$stage_gpu_uuid"
nvidia-smi --id="$stage_gpu_uuid" --query-gpu=name,uuid,memory.total,driver_version --format=csv > "$stage_run_dir/gpu.csv"
"$UV_PROJECT_ENVIRONMENT/bin/python" "$HOME/scratch/conv-ai-stage-aware-20261201/scripts/check_cuda.py" --output "$stage_run_dir/cuda_preflight.json"
nvidia-smi --id="$stage_gpu_uuid" --query-gpu=timestamp,uuid,utilization.gpu,utilization.memory,memory.used,power.draw --format=csv --loop=1 > "$stage_run_dir/gpu_telemetry.csv" 2> "$stage_run_dir/gpu_telemetry.err" &
stage_monitor_pid=$!
trap 'kill "$stage_monitor_pid" 2>/dev/null || true; wait "$stage_monitor_pid" 2>/dev/null || true' EXIT
export HF_HOME="${HF_HOME:-$HOME/scratch/.cache/huggingface}"
export PYTHONUNBUFFERED=1

echo "Host: $(hostname)"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader
echo "Arrival: ${ARRIVAL}  Users: ${USERS}  Rates/min: ${RATES}  Arms: ${ARMS}  Limit: ${LIMIT:-all}  Output: ${OUT}"

uv run --no-sync python -m PredGen.multi_user \
  --model "${MODEL}" \
  --users "${USERS}" \
  --arms "${ARMS}" \
  --seed "${SEED}" --arrival "${ARRIVAL}" --rates "${RATES}" --turns-per-conversation "${TURNS_PER_CONV}" \
  ${GATE_MS:+--gate-ms "$GATE_MS"} ${GATE_RESUME_MS:+--gate-resume-ms "$GATE_RESUME_MS"} \
  --gate-window-s "${GATE_WINDOW_S}" \
  ${SAVE_STEPS:+--save-steps} ${PRIORITY:+--priority-engine} ${MAX_BATCHED_TOKENS:+--max-num-batched-tokens "$MAX_BATCHED_TOKENS"} \
  --max-new-tokens "${MAX_NEW_TOKENS}" \
  --max-input-seconds "${MAX_INPUT_SECONDS}" \
  --output "${OUT}" \
  ${LIMIT:+--limit "$LIMIT"}
