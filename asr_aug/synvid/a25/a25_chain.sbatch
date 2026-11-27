#!/bin/bash
#SBATCH --job-name=a25_chain
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/pa2753/synvid/a25/logs/%x_%j.out
# A25 (PLAN 7.18): v1.8 Qwen re-rank (a25_chain.py) on every in-home prediction file given in $PREDS_FILE (one path per
# line), plus the validation on Tianyu's F1 plain n-best. env PREDS_FILE, OUT.
set -eo pipefail
SV=/scratch/pa2753/synvid; A=$SV/a25; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
H=/scratch/th3482/Dysarthric_ASR/runs/s3v34/home_eval_v1
export PYTHONNOUSERSITE=1 DASR_SRC=$D/code/hpc/third_party/dasr_metrics HF_HUB_OFFLINE=1; export PYTHONPATH=/scratch/pa2753/synvid/a25/pylib
nvidia-smi --query-gpu=name --format=csv,noheader
$SV/envs/latentsync/bin/python $A/code/a25_chain.py --lm $SV/models/Qwen2.5-0.5B \
  --manifest /scratch/th3482/Dysarthric_ASR/data/patients/splits/semg3_rcv_20261109_v1/roles/dc_home_all.jsonl --out ${OUT:?} --dtype ${DTYPE:-bf16} \
  --ref-pred $H/bp/decgrid_F1/c0.1_b10/evaluation/dc_home_all.predictions.json --ref-lm $H/lm/F1_c01b10_v3/Qwen2.5-0.5B.json \
  --preds $([ -n "$PREDS_FILE" ] && cat $PREDS_FILE)
echo CHAIN DONE
