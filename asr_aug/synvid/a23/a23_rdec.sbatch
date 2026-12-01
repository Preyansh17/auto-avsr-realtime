#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:30:00
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --output=/scratch/pa2753/synvid/a23/logs/%x_%j.out
# PLAN 7.23 T3r: stock decode (views id, bn stock) of the refilled in-home crops with the T0 soup. env FILL=rep|gray.
set -eo pipefail
SV=/scratch/pa2753/synvid; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export USR2_ROOT=$D/code/third_party/usr2_e9e9c94 DASR_SRC=$D/code/hpc/third_party/dasr_metrics V1_CODE=$SV/v1/code
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
A23=$SV/a23; FILL=${FILL:?}; CK=$A23/t0soup/wise_a0.75.pth; [ -f $CK ] || { echo "soup missing"; exit 2; }
HOME_M=/scratch/th3482/Dysarthric_ASR/data/patients/splits/semg3_rcv_20261109_v1/roles/dc_home_all.jsonl
nvidia-smi --query-gpu=name --format=csv,noheader; cd $USR2_ROOT
$SV/envs/usr2/bin/python $A23/code/a23_decode.py --ckpt $CK --split-root $A23/refill/$FILL/split --roles a20_home \
  --run-dir $A23/runs/fill_$FILL --beam 10 --ctc-weight 0.1 --nbest 5 --nbest-keep 20 --views id --bn stock --home-manifest $HOME_M
echo "a23 rdec $FILL done $(date)"
