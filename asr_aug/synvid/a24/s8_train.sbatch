#!/bin/bash
#SBATCH --job-name=a24_s8
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/pa2753/synvid/a24/logs/%x_%j.out
#SBATCH --open-mode=append
# A24 S8 (PLAN.md 7.8): video-only LoRA on (a) every non-heldout pool clip, (b) iPhone clips only. Steps: preprocess the
# clips the A21 TTS filter dropped (a24/s8/dataset_new.jsonl -> pre_new, skipped when done), link the training roots
# (s8_data.py link), train with the A21 vidonly recipe. Env S8=all|iphone. Resumable.
set -eo pipefail
SV=/scratch/pa2753/synvid; C=$SV/a24/code; PY=$SV/envs/ltx/bin/python; T=$SV/ext/LTX-2/packages/ltx-trainer
export C_INCLUDE_PATH=$SV/envs/uvpython/cpython-3.12.15-linux-x86_64-gnu/include/python3.12${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}
export PYTHONNOUSERSITE=1 HF_HOME=/scratch/pa2753/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $T
N=$(wc -l < $SV/a24/s8/dataset_new.jsonl); D=$( (ls $SV/a24/s8/pre_new/latents/clips 2>/dev/null || true) | wc -l)
if [ "$D" -lt "$N" ]; then
  # one-job lock so two S8 jobs do not preprocess the same files at once
  exec 9>$SV/a24/s8/pre_new.lock; flock 9
  D=$( (ls $SV/a24/s8/pre_new/latents/clips 2>/dev/null || true) | wc -l)
  [ "$D" -lt "$N" ] && LD_LIBRARY_PATH=$SV/envs/latentsync/lib S8=new $PY scripts/preprocess.py $(S8=new $PY $C/s8_cfg.py)
  flock -u 9
fi
$SV/envs/usr2/bin/python $C/s8_data.py link
Y=$($PY $C/s8_cfg.py)
$PY scripts/train.py $Y
ls -la $SV/a24/s8/train_$S8/checkpoints | tail -6
