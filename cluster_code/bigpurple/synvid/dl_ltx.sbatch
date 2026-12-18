#!/bin/bash
#SBATCH --job-name=bp_dl_ltx
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=3:00:00
#SBATCH --output=/gpfs/scratch/pa2753/synvid/logs/%x_%j.out
# Download the LTX-2.5 files used by one-stage generation (PLAN 7.13/7.14 BigPurple fallback); same names as on Torch.
set -eo pipefail
export HF_HUB_ENABLE_HF_TRANSFER=0 HF_HOME=/gpfs/scratch/pa2753/hf_home
cp -n ~/.cache/huggingface/token $HF_HOME/token 2>/dev/null || true
/gpfs/scratch/pa2753/synvid/envs/ltx/bin/hf download Lightricks/LTX-2.5 --local-dir /gpfs/scratch/pa2753/synvid/models/ltx-2.5 \
  diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors \
  vae/ltx-2.5-video-vae-bf16.safetensors vae/ltx-2.5-audio-vae-bf16.safetensors model_patches/ltx-2.5-duration-head-bf16.safetensors
ls -l /gpfs/scratch/pa2753/synvid/models/ltx-2.5/*/
