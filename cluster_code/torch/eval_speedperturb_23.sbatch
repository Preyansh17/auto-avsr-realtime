#!/bin/bash
#SBATCH --job-name=eval_speedperturb_23
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48GB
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

echo "########## convert speedperturb seed2/seed3 checkpoints (bit-exact check)"
/scratch/pa2753/envs/whisper_asr/bin/python /scratch/pa2753/convert_speedperturb_23.py

cd /scratch/pa2753/wse_pkg
for SEED in 2 3; do
  TAG="splitv1_merged_speedperturb_seed${SEED}"
  DIR="$EXP/whisper_largev3_specaug_${TAG}"
  CKPT="$DIR/openai_format/large-v3-${TAG}.pt"
  echo "########## streaming eval: ${TAG} (segment=0.6s)"
  if [[ -f "$CKPT" ]]; then
    python -m asr_baselines.whisper_streaming_eval \
      --model-path "$CKPT" \
      --manifest-tsv "$DIR/val_hyps.tsv" \
      --simulstreaming-dir /scratch/pa2753/third_party/SimulStreaming \
      --segment-length 0.6 \
      --out "$DIR/streaming_hyps_seg0.6.tsv"
  else
    echo "SKIP ${TAG}: no converted checkpoint at $CKPT"
  fi
done

echo "Finished at $(date)"
