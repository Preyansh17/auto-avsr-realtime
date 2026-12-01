#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --output=/scratch/pa2753/synvid/a23/logs/%x_%j.out
# A23 test 4: label-free BatchNorm statistics adaptation of the visual front end on the T0 soup (views id only).
# usage: sbatch -J a23_bn_causal --export=ALL,BN=causal a23_bn.sbatch      (BN = perclip | sameday | causal; soup first)
set -eo pipefail
SV=/scratch/pa2753/synvid; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export USR2_ROOT=$D/code/third_party/usr2_e9e9c94 DASR_SRC=$D/code/hpc/third_party/dasr_metrics V1_CODE=$SV/v1/code
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
A=$SV/a25; A23=$SV/a23; PY=$SV/envs/usr2/bin/python; SR=$A/split; CK=$A23/t0soup/wise_a0.75.pth
HOME_M=/scratch/th3482/Dysarthric_ASR/data/patients/splits/semg3_rcv_20261109_v1/roles/dc_home_all.jsonl
ROLES="a20_home a19_s3_oov a19_s3ov_test a19_s3_test a21_v34_test t_val65"
nvidia-smi --query-gpu=name --format=csv,noheader; cd $USR2_ROOT
BN=${BN:?set --export=ALL,BN=perclip|sameday|causal}
case $BN in perclip|sameday|causal) ;; *) echo "bad BN=$BN"; exit 2;; esac
[ -f $CK ] || { echo "run a23_soup.sbatch first"; exit 2; }
$PY $A23/code/a23_decode.py --ckpt $CK --split-root $SR --roles $ROLES --run-dir $A23/runs/bn_$BN --beam 10 --ctc-weight 0.1 \
  --nbest 5 --nbest-keep 20 --views id --bn $BN --home-manifest $HOME_M
echo "a23 bn $BN done $(date)"
