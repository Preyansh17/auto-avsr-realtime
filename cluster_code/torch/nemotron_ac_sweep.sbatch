#!/bin/bash
#SBATCH --job-name=nemotron_ac_sweep
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --gres=gpu:1
#SBATCH --partition=l40s_public
#SBATCH --time=1:30:00
#SBATCH --output=/scratch/pa2753/auto-avsr/output/%x_%j.out
#SBATCH --account=torch_pr_39_tandon_advanced
set -euo pipefail
export TMPDIR=/scratch/pa2753/.tmp
export PYTHONNOUSERSITE=1
EXP=/scratch/pa2753/experiments/nemotron_asr
LEGAL_CKPT=$EXP/nemotron_fullft_3way_legal_seed3/nemotron_best.nemo
MERGED_CKPT=$EXP/nemotron_fullft_3way_merged_seed1/nemotron_best.nemo
LEGAL_MAN=$EXP/nemotron_fullft_3way_legal_seed3/test_manifest.jsonl
MERGED_MAN=$EXP/nemotron_fullft_3way_merged_seed1/test_manifest.jsonl
for AC in "70,13" "70,6" "70,1" "70,0"; do
  TAG=$(echo "$AC" | tr "," "_")
  echo "########## att_context=${AC} legal_only test30"
  /scratch/pa2753/envs/nemo_asr/bin/python -u /scratch/pa2753/nemo_eval_pkg/asr_baselines/nemotron_streaming_eval_latency.py \
    --model "$LEGAL_CKPT" --manifest "$LEGAL_MAN" \
    --att-context-size "$AC" --left-chunks 2 \
    --out "$EXP/nemotron_fullft_3way_legal_seed3/streaming_hyps_ac${TAG}.tsv"
  echo "########## att_context=${AC} merged test40"
  /scratch/pa2753/envs/nemo_asr/bin/python -u /scratch/pa2753/nemo_eval_pkg/asr_baselines/nemotron_streaming_eval_latency.py \
    --model "$MERGED_CKPT" --manifest "$MERGED_MAN" \
    --att-context-size "$AC" --left-chunks 2 \
    --out "$EXP/nemotron_fullft_3way_merged_seed1/streaming_hyps_ac${TAG}.tsv"
done
echo "Finished at $(date)"
