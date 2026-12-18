#!/bin/bash
#SBATCH --job-name=eval_soup_speedperturb
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --gres=gpu:1
#SBATCH --partition=l40s_public
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/pa2753/auto-avsr/output/%x_%j.out
#SBATCH --account=torch_pr_39_general
set -euo pipefail
export TMPDIR=/scratch/pa2753/.tmp
export HF_HOME=/scratch/pa2753/hf_cache
export PATH=/scratch/pa2753/envs/simulstream/bin:$PATH
export LD_LIBRARY_PATH=/scratch/pa2753/envs/simulstream/lib:${LD_LIBRARY_PATH:-}
export PYTHONNOUSERSITE=1
EXP=/scratch/pa2753/experiments/whisper_asr
cd /scratch/pa2753/wse_pkg

echo "########## convert speedperturb checkpoint (bit-exact check)"
/scratch/pa2753/envs/whisper_asr/bin/python /scratch/pa2753/convert_speedperturb.py

echo "########## streaming eval: merged_soup (segment=0.6s)"
TAG="splitv1_merged_soup"
DIR="$EXP/whisper_largev3_specaug_${TAG}"
CKPT="$DIR/openai_format/large-v3-${TAG}.pt"
REF_MANIFEST="$EXP/whisper_largev3_specaug_splitv1_merged_seed1/val_hyps.tsv"
if [[ -f "$CKPT" ]]; then
  python -m asr_baselines.whisper_streaming_eval \
    --model-path "$CKPT" \
    --manifest-tsv "$REF_MANIFEST" \
    --simulstreaming-dir /scratch/pa2753/third_party/SimulStreaming \
    --segment-length 0.6 \
    --out "$DIR/streaming_hyps_seg0.6.tsv"
else
  echo "SKIP merged_soup: no converted checkpoint at $CKPT"
fi

echo "########## streaming eval: merged_speedperturb_seed1 (segment=0.6s)"
TAG="splitv1_merged_speedperturb_seed1"
DIR="$EXP/whisper_largev3_specaug_${TAG}"
CKPT="$DIR/openai_format/large-v3-${TAG}.pt"
if [[ -f "$CKPT" ]]; then
  python -m asr_baselines.whisper_streaming_eval \
    --model-path "$CKPT" \
    --manifest-tsv "$DIR/val_hyps.tsv" \
    --simulstreaming-dir /scratch/pa2753/third_party/SimulStreaming \
    --segment-length 0.6 \
    --out "$DIR/streaming_hyps_seg0.6.tsv"
else
  echo "SKIP speedperturb: no converted checkpoint at $CKPT"
fi

echo "Finished at $(date)"
