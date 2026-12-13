#!/bin/bash
#SBATCH --job-name=a24x_l2read
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=5:00:00
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --output=/scratch/pa2753/synvid/a24x/logs/%x_%j.out
# PLAN 7.24a L2 readout: a23_chain.py (fp32) over stock (validation baseline) + every <soup>__<view> decode of a24x/l2, then l2_read.py.
set -eo pipefail
SV=/scratch/pa2753/synvid; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export PYTHONNOUSERSITE=1 DASR_SRC=$D/code/hpc/third_party/dasr_metrics HF_HUB_OFFLINE=1 PYTHONPATH=$SV/a25/pylib
TAG=${TAG:?}; PREDS=""
for r in a20_home a19_s3_oov a19_s3_test a19_s3ov_test a21_v34_test t_val65; do PREDS="$PREDS stock=$SV/a25/runs/T0/soup/a0.75/evaluation/$r.predictions.json"; done
for pair in T0t:T0t_soup T0tR2:T0t_soupR2 T0tR3:T0tR3_soup T0tR4:T0tR4_soup T0_nophoto:T0_nophoto_soup; do
  s=${pair%%:*}; d=$SV/a24x/l2/${pair#*:}
  for vd in $d/*/; do v=$(basename $vd); for f in $vd/evaluation/*.predictions.json; do [ -f $f ] && PREDS="$PREDS ${s}__$v=$f"; done; done
done
nvidia-smi --query-gpu=name --format=csv,noheader
$SV/envs/latentsync/bin/python $SV/a23/code/a23_chain.py --tag $TAG --dtype fp32 --preds $PREDS
$SV/envs/latentsync/bin/python $SV/a24x/code/l2_read.py --chain $SV/a23/score/$TAG.json
echo "a24x l2read $TAG done $(date)"
