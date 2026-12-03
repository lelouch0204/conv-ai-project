#!/bin/bash
#SBATCH --job-name=predgen-probe
#SBATCH --partition=ice-gpu
#SBATCH --output=PredGen/slurm-probe-%j.out
#SBATCH --error=PredGen/slurm-probe-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH --time=00:20:00

# Submit from the repo root:
#   sbatch PredGen/run_probe.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-/home/hice1/arevinipati3/scratch/conv-ai-predgen}"

module load uv
export HF_HOME="${HF_HOME:-$HOME/scratch/.cache/huggingface}"
export PYTHONUNBUFFERED=1

echo "Host: $(hostname)"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader

uv run --no-sync python -m PredGen.probe_prefix_cache
