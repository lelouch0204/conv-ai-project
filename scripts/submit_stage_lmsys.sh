#!/bin/bash
# Submit-and-return helper. Each task compares policies on one workload/seed.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p results/stage_lmsys
export GPU_PARTITION="${GPU_PARTITION:-ice-gpu}" GPU_TYPE="${GPU_TYPE:-rtx_6000}"
export RUN_KIND="${1:-smoke}"
case "$RUN_KIND" in
  smoke)
    export LOADS="${LOADS:-heavy}" SEEDS="${SEEDS:-1}"
    export TARGET_TURNS="${TARGET_TURNS:-4}" MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
    stage_walltime="${GPU_WALLTIME:-00:45:00}"
    ;;
  full)
    export LOADS="${LOADS:-light,intermediate,heavy}" SEEDS="${SEEDS:-1}"
    export TARGET_TURNS="${TARGET_TURNS:-100}" MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
    stage_walltime="${GPU_WALLTIME:-01:30:00}"
    ;;
  *) echo "Usage: bash scripts/submit_stage_lmsys.sh smoke|full" >&2; exit 2 ;;
esac
IFS=',' read -r -a stage_loads <<< "$LOADS"
IFS=',' read -r -a stage_seeds <<< "$SEEDS"
stage_last_task=$(( ${#stage_loads[@]} * ${#stage_seeds[@]} - 1 ))
stage_resource_options=()
if [[ -n "${GPU_EXCLUDE_NODES:-}" ]]; then
  stage_resource_options+=(--exclude="$GPU_EXCLUDE_NODES")
fi
stage_job=$(sbatch --parsable --chdir="$PWD" --export=ALL \
  --partition="$GPU_PARTITION" --gres="gpu:${GPU_TYPE}:1" \
  "${stage_resource_options[@]}" \
  --array="0-${stage_last_task}%${MAX_PARALLEL_JOBS:-1}" --time="$stage_walltime" \
  scripts/run_stage_lmsys.sbatch)
echo "Submitted job array $stage_job ($RUN_KIND, $GPU_PARTITION/$GPU_TYPE, $((stage_last_task + 1)) tasks, $stage_walltime per task)."
echo "Monitor: squeue -j ${stage_job%%;*}"
echo "Logs: $PWD/results/stage_lmsys/slurm-${stage_job%%;*}_*.out"
