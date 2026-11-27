#!/bin/bash
#SBATCH --job-name=a21_lora_train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/pa2753/synvid/a21/logs/%x_%j.out
#SBATCH --open-mode=append
# A21 step 6 (README A21 "Step 6 design" / "Step 6 exploratory sweep"): preprocess the dataset (latents, text embeddings,
# audio latents), then train the I2V LoRA with the trainer's own script. VAR= base (unset) | lowlr | vidonly | r128ff | c70
# (a21_lora_cfg.py). c70 first renders its 0.7-crop clips (a21_lora_data.py, A21_CROP=0.7) from the shared retimed audio.
# Resumable: rendering and preprocessing skip existing items, training resumes from the latest checkpoint.
set -eo pipefail
SV=/scratch/pa2753/synvid; C=$SV/a21/code; PY=$SV/envs/ltx/bin/python; T=$SV/ext/LTX-2/packages/ltx-trainer
export C_INCLUDE_PATH=$SV/envs/uvpython/cpython-3.12.15-linux-x86_64-gnu/include/python3.12${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}
export PYTHONNOUSERSITE=1 HF_HOME=/scratch/pa2753/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VAR=${VAR:-}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
DS=""; [ "$VAR" = c70 ] && DS=_c70
if [ "$VAR" = c70 ]; then
  export A21_CROP=0.7 PATH=$SV/envs/latentsync/bin:$PATH
  for i in $(seq 0 15); do $SV/envs/usr2/bin/python $C/a21_lora_data.py render $i 16 & done; wait
  /scratch/pa2753/envs/nemo_asr/bin/python $C/a21_lora_data.py dataset
fi
[ -s $SV/a21/lora/dataset$DS.jsonl ] || { echo "no dataset$DS.jsonl"; exit 2; }
Y=$($PY $C/a21_lora_cfg.py)
cd $T
# torchaudio.load goes through torchcodec, which needs FFmpeg shared libraries: without them every audio load fails
# silently and no audio latents are written. Use the FFmpeg libraries of envs/latentsync for preprocessing only.
# --overwrite only when the audio latents are incomplete (first base run wrote video latents and captions without audio).
P=$SV/a21/lora/precomputed$DS
N=$(wc -l < $SV/a21/lora/dataset$DS.jsonl); NA=$( (ls $P/audio_latents/clips$DS 2>/dev/null || true) | wc -l)  # dir absent before first audio run
OW=""; [ "$NA" -lt "$N" ] && [ -d $P/latents ] && OW=--overwrite
# vidonly shares base preprocessing and must not rewrite its manifest
[ "$VAR" = vidonly ] || LD_LIBRARY_PATH=$SV/envs/latentsync/lib $PY scripts/preprocess.py $Y $OW
echo "audio latents: $( (ls $P/audio_latents/clips$DS 2>/dev/null || true) | wc -l) of $N"
$PY scripts/train.py $Y
ls -la $(dirname $Y)/train${VAR:+_$VAR}/checkpoints 2>/dev/null | tail -6
