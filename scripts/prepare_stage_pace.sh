#!/bin/bash
# Run on a PACE login node: installs locked dependencies and caches model files;
# it never loads the model onto a GPU.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
module load python/3.12.5
export PATH="$HOME/scratch/.tools/conv-ai-uv/bin:$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/scratch/.cache/uv}"
export HF_HOME="${HF_HOME:-$HOME/scratch/.cache/huggingface}"
export MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-7B-Instruct}"
export STAGE_MODEL_METADATA="${STAGE_MODEL_METADATA:-$PWD/results/stage_lmsys/model.json}"
mkdir -p results/stage_lmsys
uv sync --frozen --extra dev --python 3.12
HF_HUB_OFFLINE=0 uv run --no-sync python - <<'PY'
import json, os
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
model = os.environ['MODEL_NAME']
revision = HfApi().model_info(model, revision=os.environ.get('MODEL_REVISION') or 'main').sha
snapshot = snapshot_download(model, revision=revision,
    allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', '*.tiktoken'])
path = Path(os.environ['STAGE_MODEL_METADATA'])
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps({'model': model, 'revision': revision, 'snapshot': snapshot}, indent=2) + '\n')
print(f'Cached {model} at immutable revision {revision}')
print(f'Model receipt: {path}')
PY
uv run --no-sync python -m unittest discover -s tests -v
echo "Prepared. Submit a small check with: bash scripts/submit_stage_lmsys.sh smoke"
