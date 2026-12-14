#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --job-name=a28_f1_roles
#SBATCH --output=/scratch/pa2753/synvid/a28/logs/%x_%j.out
# PLAN 7.31.12: Tianyu's deployed F1 (his delivered WiSE 0.75 file, read-only) plain decode (no LM, no fusion) on the offline roles,
# same trainer-side decoder and flags as the soups' a0.75 decode (a24x/code/t.sbatch): beam 10, CTC 0.1. Restartable (usr2_eval skips written roles).
set -eo pipefail
SV=/scratch/pa2753/synvid; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export USR2_ROOT=$D/code/third_party/usr2_e9e9c94 DASR_SRC=$D/code/hpc/third_party/dasr_metrics PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=$SV/envs/usr2/bin/python; C=$SV/v1/code; SR=$SV/a25/split
CK=$D/model/semg3_usr2_F1_a075_20261027.pth; R=$SV/a28/runs/F1/roles; mkdir -p $R
nvidia-smi --query-gpu=name --format=csv,noheader | tee -a $R/gpu.txt; cd $USR2_ROOT
$PY $C/usr2_eval.py --ckpt $CK --backbone resnet_transformer_huge --modality v --split-root $SR --beam 10 --ctc-weight 0.1 --nbest 5 --nbest-keep 20 \
  --roles a19_s3_test a19_s3_oov a19_s3ov_test a21_v34_test t_val65 --run-dir $R
echo "f1_roles done $(date)"
