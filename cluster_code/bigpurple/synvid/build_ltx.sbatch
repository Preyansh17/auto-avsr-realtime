#!/bin/bash
#SBATCH --job-name=bp_build_ltx
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=/gpfs/scratch/pa2753/synvid/logs/%x_%j.out
# BigPurple fallback for PLAN 7.13/7.14 LTX generation: same LTX-2 checkout (commit 4f52161 + Torch uv.lock), venv envs/ltx.
set -eo pipefail
export UV_CACHE_DIR=/gpfs/scratch/pa2753/uv_cache UV_PYTHON_INSTALL_DIR=/gpfs/scratch/pa2753/uv_python
cd /gpfs/scratch/pa2753/synvid/ext/LTX-2
UV_PROJECT_ENVIRONMENT=/gpfs/scratch/pa2753/synvid/envs/ltx ~/.local/bin/uv sync --frozen --python 3.12 2>&1 | tail -20
/gpfs/scratch/pa2753/synvid/envs/ltx/bin/python -c "import torch, ltx_pipelines; print(torch.__version__, torch.version.cuda)"
