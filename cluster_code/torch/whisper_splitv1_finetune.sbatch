#!/bin/bash
#SBATCH --job-name=whisper_splitv1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=32GB
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:1
#SBATCH --partition=l40s_public
#SBATCH --output=/scratch/pa2753/auto-avsr/output/%x_%j.out
#SBATCH --account=torch_pr_39_general
set -euo pipefail

# Full-FT Whisper large-v3 + SpecAugment (current best recipe) on the new
# audited three-way split (legal/legacy/merged), legacy getting an honest
# train/val/test split for the first time. DOMAIN in {legal,legacy,merged},
# SEED in {1,2,3} must be set by the caller.

: "${DOMAIN:?set DOMAIN=legal|legacy|merged}"
: "${SEED:?set SEED=1|2|3}"

export PROJECT_ROOT="/home/pa2753/auto-avsr-realtime"
export WHISPER_ENV="/scratch/pa2753/envs/whisper_asr"
export WHISPER_PY="${WHISPER_ENV}/bin/python"
export HF_HOME="${HF_HOME:-/scratch/pa2753/hf_cache}"
export TMPDIR=/scratch/pa2753/.tmp
export PYTHONNOUSERSITE=1
mkdir -p /scratch/pa2753/auto-avsr/output

SPLIT_ROOT=/scratch/th3482/LipVideoData/patient_legal298_legacy96_split_v1
ROOT_DIR="${SPLIT_ROOT}"
TRAIN_FILE=/scratch/pa2753/avsr_realtime/labels/splitv1/${DOMAIN}/train_spm1023.csv
VAL_FILE=/scratch/pa2753/avsr_realtime/labels/splitv1/${DOMAIN}/val_spm1023.csv
TEST_FILE=/scratch/pa2753/avsr_realtime/labels/splitv1/${DOMAIN}/test_spm1023.csv
for f in "$TRAIN_FILE" "$VAL_FILE" "$TEST_FILE"; do
  [[ -s "$f" ]] || { echo "[FATAL] missing $f" >&2; exit 3; }
done

SP_MODEL="${PROJECT_ROOT}/spm/spm_unigram_1023.model"
EXP_DIR=/scratch/pa2753/experiments/whisper_asr
EXP_NAME="whisper_largev3_specaug_splitv1_${DOMAIN}_seed${SEED}"

echo "Starting at $(date) on $(hostname): DOMAIN=${DOMAIN} SEED=${SEED} EXP_NAME=${EXP_NAME}"
echo "TRAIN_FILE=${TRAIN_FILE} ($(wc -l < "$TRAIN_FILE") rows)"
echo "VAL_FILE=${VAL_FILE} ($(wc -l < "$VAL_FILE") rows)"
echo "TEST_FILE=${TEST_FILE} ($(wc -l < "$TEST_FILE") rows)"

cd "${PROJECT_ROOT}"
export SEED

"${WHISPER_PY}" -m asr_baselines.whisper_finetune \
  --model openai/whisper-large-v3 \
  --root-dir "${ROOT_DIR}" \
  --train-file "${TRAIN_FILE}" \
  --val-file "${VAL_FILE}" \
  --sp-model-path "${SP_MODEL}" \
  --output-dir "${EXP_DIR}/${EXP_NAME}" \
  --epochs 30 \
  --learning-rate 1e-5 \
  --batch-size 8 \
  --grad-accum 2 \
  --precision bf16 \
  --unfreeze-encoder-layers -1 \
  --train-decoder \
  --num-workers 4

"${WHISPER_PY}" -m asr_baselines.whisper_eval \
  --model "${EXP_DIR}/${EXP_NAME}/best" \
  --root-dir "${ROOT_DIR}" \
  --label-file "${TEST_FILE}" \
  --sp-model-path "${SP_MODEL}" \
  --out "${EXP_DIR}/${EXP_NAME}/val_hyps.tsv"

echo "Finished at $(date)"
