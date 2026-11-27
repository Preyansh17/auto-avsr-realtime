#!/bin/bash
#SBATCH --job-name=a21_lora_data
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=6:00:00
#SBATCH --output=/scratch/pa2753/synvid/a21/logs/%x_%j.out
#SBATCH --open-mode=append
# A21 step 6 training set (README A21 "Step 6 design"): Higgs audio x 2 attempts (4 parallel workers keep the GPU busy),
# whisper exact-match check, HuBERT timings, retime to the patient's video-CTC timings, render 768x768 clips, dataset.jsonl.
# Resumable. 4 Higgs workers need > 44 GB: submit without l40s. align_words.py calls a bare ffmpeg (PATH).
set -eo pipefail
SV=/scratch/pa2753/synvid; C=$SV/a21/code; P=/scratch/pa2753/envs/nemo_asr/bin/python; NW=4
export PATH=$SV/envs/latentsync/bin:$PATH HF_HOME=/scratch/pa2753/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
for att in 1 2; do
  for i in $(seq 0 $((NW-1))); do PYTHONPATH=/scratch/pa2753/higgs_site $P $C/a21_lora_data.py tts $att $i $NW > $SV/a21/lora/tts_${att}_$i.log 2>&1 & done
  wait
  $P $C/a21_lora_data.py check
done
$P $C/a21_lora_data.py align
$P $C/a21_lora_data.py retime > $SV/a21/lora/retime.log 2>&1
for i in $(seq 0 15); do $SV/envs/usr2/bin/python $C/a21_lora_data.py render $i 16 & done
wait
$P $C/a21_lora_data.py dataset
