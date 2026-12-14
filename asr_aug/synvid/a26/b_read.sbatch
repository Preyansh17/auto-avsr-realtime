#!/bin/bash
#SBATCH --job-name=a26_bread
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=3:00:00
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --output=/scratch/pa2753/synvid/a26/logs/%x_%j.out
# PLAN 7.26 base-B readout: one fp32 a23_chain.py run over stock (baseline, first), T0t, T0tR2 (T0 ref), TRall (BR1) and
# TRallR2 (BR2) / TRallx4 (BX4), then b_read.py. env TAG: b0 = BR1 only; br = + TRallR2 (required); x4 = + TRallx4 (required).
set -eo pipefail
SV=/scratch/pa2753/synvid; A=$SV/a25/runs; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export PYTHONNOUSERSITE=1 DASR_SRC=$D/code/hpc/third_party/dasr_metrics HF_HUB_OFFLINE=1 PYTHONPATH=$SV/a25/pylib
TAG=${TAG:?}; ROLES="a20_home a19_s3_oov a19_s3_test a19_s3ov_test a21_v34_test t_val65"; PREDS=""
add() { local n=$1 d=$2; [ -f $d/a0.75/evaluation/a20_home.predictions.json ] || { echo "missing $n ($d)"; exit 2; }
  for r in $ROLES; do PREDS="$PREDS $n=$d/a0.75/evaluation/$r.predictions.json"; done; }
add stock $A/T0/soup; add T0t $A/T0t/soup; add T0tR2 $A/T0t/soupR2; add TRall $A/TRall/soup
case $TAG in b0) ;; br) add TRallR2 $A/TRallR2/soup ;; x4) add TRallx4 $A/TRallx4/soup ;; *) echo "bad TAG $TAG"; exit 2 ;; esac
nvidia-smi --query-gpu=name --format=csv,noheader
$SV/envs/latentsync/bin/python $SV/a23/code/a23_chain.py --tag a26_$TAG --dtype fp32 --preds $PREDS
$SV/envs/latentsync/bin/python $SV/a26/code/b_read.py --chain $SV/a23/score/a26_$TAG.json
echo "a26 b_read $TAG done $(date)"
