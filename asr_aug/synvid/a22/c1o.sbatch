#!/bin/bash
#SBATCH --job-name=a22_c1o
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch/pa2753/synvid/a22/logs/%x_%j.out
# PLAN 7.25 C1O: items (R final, O canvases) -> SDXL inpainting 0.1 outpaint (3 candidates) -> MediaPipe QA + selection.
# Restart-safe. Env: none. GPU must not be sm_100 (latentsync torch 2.5.1+cu121): submit with --constraint=a100|h100|h200.
set -eo pipefail
SV=/scratch/pa2753/synvid; X=$SV/a22/code
export PYTHONNOUSERSITE=1 HF_HOME=/scratch/pa2753/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
nvidia-smi --query-gpu=name --format=csv,noheader
# latentsync env lacks tqdm (lives in ~/.local, hidden by PYTHONNOUSERSITE); a22/c1o/pylib holds only tqdm + its dist-info
PYTHONPATH=$SV/a22/c1o/pylib $SV/envs/latentsync/bin/python $X/c1o_items.py
PYTHONPATH=$SV/a22/c1o/pylib $SV/envs/latentsync/bin/python $X/c1o_outpaint.py
$SV/envs/devcrop/bin/python $X/c1o_qa.py
echo "a22 C1O items done $(date)"
