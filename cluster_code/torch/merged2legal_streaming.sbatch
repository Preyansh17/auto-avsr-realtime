#!/bin/bash
#SBATCH --job-name=w_merged2legal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --gres=gpu:1
#SBATCH --partition=l40s_public
#SBATCH --time=1:30:00
#SBATCH --output=/scratch/pa2753/auto-avsr/output/%x_%j.out
#SBATCH --account=torch_pr_39_general
set -euo pipefail
export TMPDIR=/scratch/pa2753/.tmp
export HF_HOME=/scratch/pa2753/hf_cache
export PATH=/scratch/pa2753/envs/simulstream/bin:$PATH
export LD_LIBRARY_PATH=/scratch/pa2753/envs/simulstream/lib:${LD_LIBRARY_PATH:-}
export PYTHONNOUSERSITE=1
EXP=/scratch/pa2753/experiments/whisper_asr
MANIFEST=/scratch/pa2753/wse_pkg/legal_test_manifest.tsv
cd /scratch/pa2753/wse_pkg
for SEED in 1 2 3; do
  TAG=splitv1_merged_wdwarmup_seed${SEED}
  DIR=$EXP/whisper_largev3_specaug_${TAG}
  CKPT=$DIR/openai_format/large-v3-${TAG}.pt
  echo "########## merged_wdwarmup_seed${SEED} -> LEGAL test30 (seg1.2 ft18)"
  /scratch/pa2753/envs/simulstream/bin/python -m asr_baselines.whisper_streaming_eval \
    --model-path "$CKPT" \
    --manifest-tsv "$MANIFEST" \
    --simulstreaming-dir /scratch/pa2753/third_party/SimulStreaming \
    --segment-length 1.2 --frame-threshold 18 \
    --out "$DIR/streaming_hyps_merged2legal_seg1.2_ft18.tsv"
done
echo "Finished at $(date)"
