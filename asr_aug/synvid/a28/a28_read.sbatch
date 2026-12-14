#!/bin/bash
#SBATCH --job-name=a28_read
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --output=/scratch/pa2753/synvid/a28/logs/%x_%j.out
# PLAN 7.28 readout: two a23_chain.py runs over the same n-bests, bf16 (his re-rank dtype; primary for the 81 question) and fp32
# (our 7.24a dtype; descriptive), each one run: stock (stored, chain validation baseline, first), his saved F1 n-bests, our F1
# decodes (fp32 / fp32+fusion / q8 / q8+fusion), the four 7.24a T0 soups' stored decodes and their four new decodes. Then
# a28_read.py (gates + split). env TAG (output prefix).
set -eo pipefail
SV=/scratch/pa2753/synvid; A=$SV/a25/runs; W=$SV/a28; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export PYTHONNOUSERSITE=1 DASR_SRC=$D/code/hpc/third_party/dasr_metrics HF_HUB_OFFLINE=1 PYTHONPATH=$SV/a25/pylib
TAG=${TAG:?}; ROLES="a20_home a19_s3_oov a19_s3_test a19_s3ov_test a21_v34_test t_val65"; PREDS=""; NJ="{"
one() { [ -f $2 ] || { echo "missing $1 ($2)"; exit 3; }; PREDS="$PREDS $1=$2"; NJ="$NJ\"$1\": \"$2\","; }
for r in $ROLES; do PREDS="$PREDS stock=$A/T0/soup/a0.75/evaluation/$r.predictions.json"; done; NJ="$NJ\"stock\": \"$A/T0/soup/a0.75/evaluation/a20_home.predictions.json\","
for n in his_plain his_q8 his_q8fus his_fp32fus; do one $n $W/his/$n/evaluation/a20_home.predictions.json; done
for m in F1 T0t T0tR2 T0tR3 T0tR4; do
  one ${m}_fp32 $W/runs/$m/fp32/evaluation/a20_home.predictions.json
  one ${m}_fp32fus $W/runs/$m/fp32/fus_lm0.1_lb0/evaluation/a20_home.predictions.json
  one ${m}_q8 $W/runs/$m/q8/evaluation/a20_home.predictions.json
  one ${m}_q8fus $W/runs/$m/q8/fus_lm0.1_lb0/evaluation/a20_home.predictions.json
done
one T0t_old $A/T0t/soup/a0.75/evaluation/a20_home.predictions.json; one T0tR2_old $A/T0t/soupR2/a0.75/evaluation/a20_home.predictions.json
one T0tR3_old $A/T0tR3/soup/a0.75/evaluation/a20_home.predictions.json; one T0tR4_old $A/T0tR4/soup/a0.75/evaluation/a20_home.predictions.json
NJ="${NJ%,}}"; mkdir -p $W/read; echo "$NJ" > $W/read/names_$TAG.json
nvidia-smi --query-gpu=name --format=csv,noheader
for DT in bf16 fp32; do
  $SV/envs/latentsync/bin/python $SV/a23/code/a23_chain.py --tag ${TAG}_$DT --dtype $DT --preds $PREDS
done
$SV/envs/latentsync/bin/python $W/code/a28_read.py --tag $TAG --names $W/read/names_$TAG.json
echo "a28 read $TAG done $(date)"
