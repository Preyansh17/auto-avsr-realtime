#!/bin/bash
#SBATCH --job-name=whisper_beam2_smoke
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --gres=gpu:1
#SBATCH --partition=l40s_public
#SBATCH --time=0:30:00
#SBATCH --output=/scratch/pa2753/auto-avsr/output/%x_%j.out
#SBATCH --account=torch_pr_39_general
set -euo pipefail
export TMPDIR=/scratch/pa2753/.tmp
export HF_HOME=/scratch/pa2753/hf_cache
export PATH=/scratch/pa2753/envs/simulstream/bin:$PATH
export LD_LIBRARY_PATH=/scratch/pa2753/envs/simulstream/lib:${LD_LIBRARY_PATH:-}
export PYTHONNOUSERSITE=1
EXP=/scratch/pa2753/experiments/whisper_asr
DIR="$EXP/whisper_largev3_specaug_splitv1_merged_seed1"
cd /scratch/pa2753/wse_pkg
echo "########## beam=2 smoke test, merged_seed1, segment=0.6s"
timeout 600 /scratch/pa2753/envs/simulstream/bin/python -m asr_baselines.whisper_streaming_eval \
  --model-path "$DIR/openai_format/large-v3-splitv1_merged_seed1.pt" \
  --manifest-tsv "$DIR/val_hyps.tsv" \
  --simulstreaming-dir /scratch/pa2753/third_party/SimulStreaming \
  --segment-length 0.6 --beams 2 \
  --out "$DIR/streaming_hyps_seg0.6_beam2_SMOKE.tsv"
echo "Finished at $(date)"
