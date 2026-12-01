"""Small CUDA-allocation preflight; invoke only inside a GPU Slurm allocation."""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('CUDA preflight must run inside a Slurm GPU job')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in this allocation')
    x = torch.ones((32, 32), device='cuda', dtype=torch.float16)
    result = x @ x
    torch.cuda.synchronize()
    if not bool(torch.all(result == 32).item()):
        raise RuntimeError('CUDA float16 matrix-multiplication check failed')
    info = dict(device=torch.cuda.get_device_name(),
                capability=list(torch.cuda.get_device_capability()),
                visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                torch=torch.__version__, cuda=torch.version.cuda, passed=True)
    args.output.write_text(json.dumps(info, indent=2) + '\n')
    print('CUDA preflight passed:', json.dumps(info), flush=True)


if __name__ == '__main__':
    main()
