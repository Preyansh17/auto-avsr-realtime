#!/bin/bash
#SBATCH --job-name=whisper_ft_sweep
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --gres=gpu:1
#SBATCH --partition=l40s_public
#SBATCH --time=3:00:00
#SBATCH --output=/scratch/pa2753/auto-avsr/output/%x_%j.out
#SBATCH --account=torch_pr_39_tandon_advanced
set -euo pipefail
export TMPDIR=/scratch/pa2753/.tmp
export HF_HOME=/scratch/pa2753/hf_cache
export PATH=/scratch/pa2753/envs/simulstream/bin:$PATH
export LD_LIBRARY_PATH=/scratch/pa2753/envs/simulstream/lib:${LD_LIBRARY_PATH:-}
export PYTHONNOUSERSITE=1
EXP=/scratch/pa2753/experiments/whisper_asr
LEGAL_CKPT=$EXP/whisper_largev3_specaug_3way_full_seed1/openai_format/large-v3-patient-ft-v2.pt
MERGED_CKPT=$EXP/whisper_largev3_specaug_3way_merged_seed3/openai_format/large-v3-patient-ft-merged-s3.pt
LEGAL_TSV=$EXP/whisper_largev3_specaug_3way_full_seed1/val_hyps.tsv
MERGED_TSV=$EXP/whisper_largev3_specaug_3way_merged_seed1/val_hyps.tsv
cd /scratch/pa2753/wse_pkg
for FT in 25 18 12; do
  echo "########## frame_threshold=${FT} (segment=0.6s) legal_only test30"
  /scratch/pa2753/envs/simulstream/bin/python -m asr_baselines.whisper_streaming_eval \
    --model-path "$LEGAL_CKPT" --manifest-tsv "$LEGAL_TSV" \
    --simulstreaming-dir /scratch/pa2753/third_party/SimulStreaming \
    --segment-length 0.6 --frame-threshold "$FT" \
    --out "$EXP/whisper_largev3_specaug_3way_full_seed1/streaming_hyps_seg0.6_ft${FT}.tsv"
  echo "########## frame_threshold=${FT} (segment=0.6s) merged test40"
  /scratch/pa2753/envs/simulstream/bin/python -m asr_baselines.whisper_streaming_eval \
    --model-path "$MERGED_CKPT" --manifest-tsv "$MERGED_TSV" \
    --simulstreaming-dir /scratch/pa2753/third_party/SimulStreaming \
    --segment-length 0.6 --frame-threshold "$FT" \
    --out "$EXP/whisper_largev3_specaug_3way_merged_seed3/streaming_hyps_seg0.6_ft${FT}.tsv"
done
echo "Finished at $(date)"
