#!/bin/bash
#SBATCH --job-name=stage-lmsys
#SBATCH --partition=ice-gpu
#SBATCH --account=ece
#SBATCH --qos=coe-ice
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=results/stage_lmsys/slurm-%A_%a.out
#SBATCH --error=results/stage_lmsys/slurm-%A_%a.err

# Prefer the submit helper, which computes the array size from LOADS and SEEDS.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project checkout}"
module load python/3.12.5
export PATH="$HOME/scratch/.tools/conv-ai-uv/bin:$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/scratch/.cache/uv}"
export HF_HOME="${HF_HOME:-$HOME/scratch/.cache/huggingface}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$HOME/scratch/.cache/stage-${GPU_TYPE:-rtx_6000}}"
export HF_HUB_OFFLINE=1 VLLM_BATCH_INVARIANT=0 PYTHONUNBUFFERED=1
export STAGE_MODEL_METADATA="${STAGE_MODEL_METADATA:-$PWD/results/stage_lmsys/model.json}"
IFS=',' read -r -a stage_loads <<< "${LOADS:-light,intermediate,heavy}"
IFS=',' read -r -a stage_seeds <<< "${SEEDS:-1}"
stage_task="${SLURM_ARRAY_TASK_ID:-0}"
stage_load_index=$((stage_task / ${#stage_seeds[@]}))
stage_seed_index=$((stage_task % ${#stage_seeds[@]}))
if (( stage_load_index >= ${#stage_loads[@]} )); then
  echo "Array index exceeds configured load/seed grid" >&2; exit 2
fi
stage_load="${stage_loads[$stage_load_index]}"
stage_seed="${stage_seeds[$stage_seed_index]}"
stage_root="results/stage_lmsys/run-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}"
stage_out="$stage_root/task-${stage_task}-${stage_load}-seed${stage_seed}"
mkdir -p "$stage_out" "$XDG_CACHE_HOME"
mapfile -t stage_model < <(uv run --no-sync python - <<'PY'
import json, os
from pathlib import Path
info = json.loads(Path(os.environ['STAGE_MODEL_METADATA']).read_text())
print(info['model'])
print(info['revision'])
print(Path(info['snapshot']).parents[2])
PY
)
if (( ${#stage_model[@]} != 3 )); then
  echo "Run bash scripts/prepare_stage_pace.sh first to cache and pin the model" >&2; exit 2
fi
export HF_HUB_CACHE="${stage_model[2]}"
cp "$STAGE_MODEL_METADATA" "$stage_out/model.json"
git rev-parse HEAD > "$stage_out/code_commit.txt"
git status --short > "$stage_out/git_status.txt"
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv
echo "Run kind: ${RUN_KIND:-full}; load=$stage_load; seed=$stage_seed; output=$stage_out"
echo "Model: ${stage_model[0]}; revision=${stage_model[1]}; dtype=${DTYPE:-float16}"
stage_monitor_pid=""
stage_cleanup() {
  if [[ -n "$stage_monitor_pid" ]]; then
    kill "$stage_monitor_pid" 2>/dev/null || true
    wait "$stage_monitor_pid" 2>/dev/null || true
  fi
}
trap stage_cleanup EXIT
# PACE cgroups can remap GPU indexes; Slurm's global number is not an NVML
# index inside the job. This allocation requests one GPU, so select its UUID.
read -r stage_gpu_uuid < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES="$stage_gpu_uuid"
nvidia-smi --id="$stage_gpu_uuid" --query-gpu=uuid,compute_mode --format=csv
nvidia-smi --id="$stage_gpu_uuid" \
  --query-gpu=timestamp,uuid,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
  --format=csv --loop=1 > "$stage_out/gpu_telemetry.csv" 2> "$stage_out/gpu_telemetry.err" &
stage_monitor_pid=$!
uv run --no-sync python scripts/check_cuda.py --output "$stage_out/cuda_preflight.json"
uv run --no-sync python scripts/build_lmsys_traces.py --full_benchmark \
  --output_dir "$stage_out/data"
stage_options=()
if [[ -n "${STAGE_DECODE_PROFILE:-}" ]]; then
  stage_options+=(--stage_decode_profile "$STAGE_DECODE_PROFILE")
fi
if [[ "${STAGE_NO_ADAPTIVE_BUDGET:-0}" == 1 ]]; then
  stage_options+=(--stage_no_adaptive_budget)
fi
if [[ "${STAGE_NO_REUSE_RANKING:-0}" == 1 ]]; then
  stage_options+=(--stage_no_reuse_ranking)
fi
set +e
uv run --no-sync python scripts/run_experiment.py --mode vllm \
  --model_name "${stage_model[0]}" --model_revision "${stage_model[1]}" --dtype "${DTYPE:-float16}" \
  --data_dir "$stage_out/data" --split benchmark \
  --policies "${POLICIES:-no_draft,fixed_interval,load_reuse_adaptive,stage_aware,stage_aware_reuse}" \
  --loads "$stage_load" --seeds "$stage_seed" \
  --target_turns "${TARGET_TURNS:-100}" --warmup_turns 0 \
  --max_new_tokens "${MAX_NEW_TOKENS:-2048}" --max_batch_size "${MAX_BATCH_SIZE:-8}" \
  --prefill_chunk_tokens "${PREFILL_CHUNK_TOKENS:-512}" \
  --stage_max_background_sequences "${STAGE_MAX_BACKGROUND_SEQUENCES:-2}" \
  --stage_prefill_token_budget "${STAGE_PREFILL_TOKEN_BUDGET:-256}" \
  --stage_max_decode_step_ms "${STAGE_MAX_DECODE_STEP_MS:-100}" \
  --stage_max_decode_slowdown "${STAGE_MAX_DECODE_SLOWDOWN:-0.10}" \
  "${stage_options[@]}" --output_dir "$stage_out/metrics"
stage_status=$?
set -e
echo "Runner exit code: $stage_status"
echo "$stage_status" > "$stage_out/runner_exit_code.txt"
if [[ "$stage_status" == 0 ]]; then
  uv run --no-sync python scripts/visualize_run.py "$stage_out/metrics/turns_vllm_benchmark.jsonl" --ascii
else
  echo "Check metrics/validation_vllm_benchmark.json or the error log. Failed checks remain diagnostic results."
fi
exit "$stage_status"
