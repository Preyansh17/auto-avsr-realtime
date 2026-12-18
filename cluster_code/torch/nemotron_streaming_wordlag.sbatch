#!/bin/bash
#SBATCH --job-name=nemotron_streaming_wordlag
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --gres=gpu:1
#SBATCH --partition=l40s_public
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/pa2753/auto-avsr/output/%x_%j.out
#SBATCH --account=torch_pr_39_general
set -euo pipefail
export TMPDIR=/scratch/pa2753/.tmp
export PYTHONNOUSERSITE=1
EXP=/scratch/pa2753/experiments/nemotron_asr
echo "########## legal_seed3 (word-lag)"
/scratch/pa2753/envs/nemo_asr/bin/python -u /scratch/pa2753/nemo_eval_pkg/asr_baselines/nemotron_streaming_eval.py \
  --model "$EXP/nemotron_fullft_3way_legal_seed3/nemotron_best.nemo" \
  --manifest "$EXP/nemotron_fullft_3way_legal_seed3/test_manifest.jsonl" \
  --word-lag \
  --out "$EXP/nemotron_fullft_3way_legal_seed3/streaming_hyps_wordlag.tsv"
echo "########## merged_seed1 (word-lag)"
/scratch/pa2753/envs/nemo_asr/bin/python -u /scratch/pa2753/nemo_eval_pkg/asr_baselines/nemotron_streaming_eval.py \
  --model "$EXP/nemotron_fullft_3way_merged_seed1/nemotron_best.nemo" \
  --manifest "$EXP/nemotron_fullft_3way_merged_seed1/test_manifest.jsonl" \
  --word-lag \
  --out "$EXP/nemotron_fullft_3way_merged_seed1/streaming_hyps_wordlag.tsv"
echo "Finished at $(date)"
