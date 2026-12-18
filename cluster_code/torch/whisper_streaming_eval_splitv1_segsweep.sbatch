#!/bin/bash
#SBATCH --job-name=whisper_streaming_splitv1_segsweep
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --gres=gpu:1
#SBATCH --partition=l40s_public
#SBATCH --time=4:00:00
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

for SEG in 1.2 0.3; do
  for DOMAIN in legal legacy merged; do
    for SEED in 1 2 3; do
      TAG="splitv1_${DOMAIN}_seed${SEED}"
      DIR="$EXP/whisper_largev3_specaug_${TAG}"
      CKPT="$DIR/openai_format/large-v3-${TAG}.pt"
      if [[ ! -f "$CKPT" ]]; then
        echo "########## SKIP ${TAG} seg=${SEG}: no converted checkpoint at $CKPT"
        continue
      fi
      echo "########## ${TAG} (segment=${SEG}s)"
      /scratch/pa2753/envs/simulstream/bin/python -m asr_baselines.whisper_streaming_eval \
        --model-path "$CKPT" \
        --manifest-tsv "$DIR/val_hyps.tsv" \
        --simulstreaming-dir /scratch/pa2753/third_party/SimulStreaming \
        --segment-length "$SEG" \
        --out "$DIR/streaming_hyps_seg${SEG}.tsv"
    done
  done
done
echo "Finished at $(date)"
