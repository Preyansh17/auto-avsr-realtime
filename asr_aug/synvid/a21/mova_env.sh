#!/bin/bash
# Build the MOVA environment on the torch login node (PLAN 6.3 step 4; compute nodes have no internet). Run by the user:
#   ssh torch bash /scratch/pa2753/synvid/a21/code/mova_env.sh
# Installs the cloned repository /scratch/pa2753/synvid/ext/MOVA (commit 1591b25) and its PyPI dependencies into envs/mova.
# Pins: diffusers 0.36.0 (the version in the checkpoint's model_index.json) and transformers >= 4.51, < 5. Without them
# uv picks the newest diffusers and falls back to transformers 4.12.2, whose tokenizers needs a Rust compiler.
# torch 2.13 = the version in envs/ltx.
set -euo pipefail
SV=/scratch/pa2753/synvid
export UV_CACHE_DIR=$SV/.uvcache
cd $SV/ext/MOVA
uv venv --allow-existing $SV/envs/mova --python 3.12
VIRTUAL_ENV=$SV/envs/mova uv pip install -e . "torch==2.13.*" "diffusers==0.36.0" "transformers>=4.51,<5"
$SV/envs/mova/bin/python -c "import torch, transformers, diffusers, mova; print('MOVA env ok: torch', torch.__version__, 'transformers', transformers.__version__, 'diffusers', diffusers.__version__)"
