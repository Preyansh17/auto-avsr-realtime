#!/bin/bash
#SBATCH --job-name=a27_read
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch/pa2753/synvid/a27/logs/%x_%j.out
# PLAN 7.27 C2 readout: one a23_chain.py run (fp32) over stock (validation baseline, first), the four Torch T0 soups (7.24a
# reference), D30_1k2 + D30_1k2R2 (MacBook-frame control = their per-clip mean; same sentences / share / recipe, both
# required), C2_F1, C2_F2 and the C2 R2 soups when present, then c2_read.py. env TAG (output name); R2REQ=1 makes C2_F1R2 /
# C2_F2R2 required (replication readout, c2_rep.sh).
# 7.27a: env ARM (default C2) / CTL (default D30_1k2) pick the arm / control directories; chain labels stay C2_F* / D30_1k2*.
set -eo pipefail
SV=/scratch/pa2753/synvid; A=$SV/a25/runs; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export PYTHONNOUSERSITE=1 DASR_SRC=$D/code/hpc/third_party/dasr_metrics HF_HUB_OFFLINE=1 PYTHONPATH=$SV/a25/pylib
TAG=${TAG:?}; ARM=${ARM:-C2}; CTL=${CTL:-D30_1k2}; ROLES="a20_home a19_s3_oov a19_s3_test a19_s3ov_test a21_v34_test t_val65"; PREDS=""; NJ="{"
add() { local n=$1 d=$2 req=${3:-1}
  if [ ! -f $d/a0.75/evaluation/a20_home.predictions.json ]; then [ $req = 1 ] && { echo "missing $n ($d)"; exit 3; }; return 0; fi
  for r in $ROLES; do PREDS="$PREDS $n=$d/a0.75/evaluation/$r.predictions.json"; done; NJ="$NJ\"$n\": \"$d\","; }
add stock $A/T0/soup; add T0t $A/T0t/soup; add T0tR2 $A/T0t/soupR2; add T0tR3 $A/T0tR3/soup; add T0tR4 $A/T0tR4/soup
add D30_1k2 $A/$CTL/soup; add C2_F1 $A/${ARM}_F1/soup; add C2_F2 $A/${ARM}_F2/soup
for f in 1 2; do [ -f $SV/a27/merge_F$f.json ] || { echo "missing a27/merge_F$f.json"; exit 3; }; done
q=0; [ "${R2REQ:-0}" = 1 ] && q=1
add D30_1k2R2 $A/$CTL/soupR2; add C2_F1R2 $A/${ARM}_F1/soupR2 $q; add C2_F2R2 $A/${ARM}_F2/soupR2 $q
NJ="${NJ%,}}"; mkdir -p $SV/a27/read; echo "$NJ" > $SV/a27/read/names_$TAG.json; echo "names: $NJ"
nvidia-smi --query-gpu=name --format=csv,noheader
$SV/envs/latentsync/bin/python $SV/a23/code/a23_chain.py --tag $TAG --dtype fp32 --preds $PREDS
$SV/envs/latentsync/bin/python $SV/a27/code/c2_read.py --chain $SV/a23/score/$TAG.json --names $SV/a27/read/names_$TAG.json
echo "a27 read $TAG done $(date)"
