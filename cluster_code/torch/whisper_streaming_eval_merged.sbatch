#!/bin/bash
#SBATCH --job-name=whisper_streaming_eval_merged
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64GB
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
EXP=/scratch/pa2753/experiments/whisper_asr
/scratch/pa2753/envs/simulstream/bin/python /scratch/pa2753/convert_merged_seed3.py
cd /scratch/pa2753/wse_pkg
echo "===== merged-trained seed3 (offline 2.64%) on merged test40, streaming"
/scratch/pa2753/envs/simulstream/bin/python -m asr_baselines.whisper_streaming_eval \
  --model-path "$EXP/whisper_largev3_specaug_3way_merged_seed3/openai_format/large-v3-patient-ft-merged-s3.pt" \
  --manifest-tsv "$EXP/whisper_largev3_specaug_3way_merged_seed1/val_hyps.tsv" \
  --simulstreaming-dir /scratch/pa2753/third_party/SimulStreaming \
  --out "$EXP/whisper_largev3_specaug_3way_merged_seed3/streaming_hyps.tsv"
echo "Finished at $(date)"
