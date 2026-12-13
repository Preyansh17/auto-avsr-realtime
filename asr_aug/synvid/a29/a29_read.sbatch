#!/bin/bash
#SBATCH --job-name=a29_read
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --output=/scratch/pa2753/synvid/a29/logs/%x_%j.out
# PLAN 7.29 readout: assemble pooled LODO / RCV in-home predictions, one fp32 a23_chain run (stock first = chain validation baseline,
# the four Torch T0 reference soups, pooled arms), then a29_read.py rules. env TAG.
set -eo pipefail
SV=/scratch/pa2753/synvid; A=$SV/a25/runs; W=$SV/a29; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export PYTHONNOUSERSITE=1 DASR_SRC=$D/code/hpc/third_party/dasr_metrics HF_HUB_OFFLINE=1 PYTHONPATH=$SV/a25/pylib
TAG=${TAG:?}; PY=$SV/envs/latentsync/bin/python; PREDS=""
for r in a20_home a19_s3_oov a19_s3_test a19_s3ov_test a21_v34_test t_val65; do PREDS="$PREDS stock=$A/T0/soup/a0.75/evaluation/$r.predictions.json"; done
PREDS="$PREDS T0t=$A/T0t/soup/a0.75/evaluation/a20_home.predictions.json T0tR2=$A/T0t/soupR2/a0.75/evaluation/a20_home.predictions.json"
PREDS="$PREDS T0tR3=$A/T0tR3/soup/a0.75/evaluation/a20_home.predictions.json T0tR4=$A/T0tR4/soup/a0.75/evaluation/a20_home.predictions.json"
POOL=$($PY $W/code/a29_read.py --assemble); [ -n "$POOL" ] || { echo "no complete fold group"; exit 3; }; echo "pooled: $POOL"
nvidia-smi --query-gpu=name --format=csv,noheader
$PY $SV/a23/code/a23_chain.py --tag $TAG --dtype fp32 --preds $PREDS $POOL
$PY $W/code/a29_read.py --tag $TAG; echo "a29 read $TAG done $(date)"
