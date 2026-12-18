#!/bin/bash
#SBATCH --job-name=simulstream_smoke3
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24GB
#SBATCH --time=0:20:00
#SBATCH --gres=gpu:1
#SBATCH --output=/scratch/pa2753/auto-avsr/output/%x_%j.out
#SBATCH --account=torch_pr_39_tandon_advanced
set -euo pipefail
cd /scratch/pa2753/third_party/SimulStreaming
/scratch/pa2753/envs/simulstream/bin/python simulstreaming_whisper.py \
  /scratch/pa2753/experiments/whisper_asr/smoke_test_clip.wav \
  --model_path /scratch/pa2753/experiments/whisper_asr/whisper_largev3_specaug_3way_full_seed1/openai_format/large-v3-patient-ft-v2.pt \
  --language en \
  --task transcribe \
  --comp_unaware \
  --never_fire
echo "Finished at $(date)"
