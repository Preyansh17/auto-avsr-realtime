#!/bin/bash
#SBATCH --job-name=whisper_streaming_eval
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --gres=gpu:1
#SBATCH --partition=l40s_public
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/pa2753/auto-avsr/output/%x_%j.out
#SBATCH --account=torch_pr_39_tandon_advanced
set -euo pipefail
export TMPDIR=/scratch/pa2753/.tmp
export HF_HOME=/scratch/pa2753/hf_cache
export PATH=/scratch/pa2753/envs/simulstream/bin:$PATH
export LD_LIBRARY_PATH=/scratch/pa2753/envs/simulstream/lib:${LD_LIBRARY_PATH:-}
export PYTHONNOUSERSITE=1
CKPT=/scratch/pa2753/experiments/whisper_asr/whisper_largev3_specaug_3way_full_seed1/openai_format/large-v3-patient-ft-v2.pt
EXP=/scratch/pa2753/experiments/whisper_asr
cd /scratch/pa2753/wse_pkg

echo "===== legal_only (test30, same membership as offline 5.46%)"
/scratch/pa2753/envs/simulstream/bin/python -m asr_baselines.whisper_streaming_eval \
  --model-path "$CKPT" \
  --manifest-tsv "$EXP/whisper_largev3_specaug_3way_full_seed1/val_hyps.tsv" \
  --simulstreaming-dir /scratch/pa2753/third_party/SimulStreaming \
  --out "$EXP/whisper_largev3_specaug_3way_full_seed1/streaming_hyps.tsv"

echo "===== merged test40 (same membership as offline 2.64% run) -- NB ckpt is the legal_only-trained model"
/scratch/pa2753/envs/simulstream/bin/python -m asr_baselines.whisper_streaming_eval \
  --model-path "$CKPT" \
  --manifest-tsv "$EXP/whisper_largev3_specaug_3way_merged_seed1/val_hyps.tsv" \
  --simulstreaming-dir /scratch/pa2753/third_party/SimulStreaming \
  --out "$EXP/whisper_largev3_specaug_3way_full_seed1/streaming_hyps_mergedtest.tsv"
echo "Finished at $(date)"
