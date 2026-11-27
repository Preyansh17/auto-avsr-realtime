#!/bin/bash
# Build the Wan2.2-S2V environment on the torch login node (PLAN 6.3 step 11; compute nodes have no internet). Run by the user:
#   ssh torch bash /scratch/pa2753/synvid/a21/code/wan_env.sh
# Repository: /scratch/pa2753/synvid/ext/Wan2.2 (commit 1ea34ff), used from its folder (not installed).
# Pins from its requirements.txt (transformers <= 4.51.3, numpy < 2). The S2V model calls flash-attn directly, so flash-attn
# comes as the prebuilt wheel from the flash-attention GitHub release matching torch 2.8 / CUDA 12 / Python 3.12 (no compile).
# The CosyVoice text-to-speech extras (requirements_s2v.txt) are not needed: the driving audio is ours.
set -euo pipefail
SV=/scratch/pa2753/synvid
export UV_CACHE_DIR=$SV/.uvcache
uv venv --allow-existing $SV/envs/wan --python 3.12
FA=https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
VIRTUAL_ENV=$SV/envs/wan uv pip install "torch==2.8.*" "torchvision==0.23.*" "torchaudio==2.8.*" "$FA" \
  "opencv-python>=4.9.0.80" "diffusers>=0.31.0" "transformers>=4.49.0,<=4.51.3" "tokenizers>=0.20.3" "accelerate>=1.1.1" \
  tqdm "imageio[ffmpeg]" easydict ftfy dashscope imageio-ffmpeg "numpy>=1.23.5,<2" einops librosa decord soundfile safetensors "peft>=0.17"
cd $SV/ext/Wan2.2
$SV/envs/wan/bin/python -c "import torch, flash_attn, transformers, diffusers, decord, librosa, wan; print('Wan env ok: torch', torch.__version__, 'flash_attn', flash_attn.__version__, 'transformers', transformers.__version__)"
