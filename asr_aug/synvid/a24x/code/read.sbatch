#!/bin/bash
#SBATCH --job-name=a24x_read
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --output=/scratch/pa2753/synvid/a24x/logs/%x_%j.out
# PLAN 7.24a readout: one a23_chain.py run (fp32) over stock (validation baseline, first), the four Torch T0 soups, T0t8, D30_1k2,
# D10_1k2 and every 7.24 soup that exists (a0.75; R arms also a1.0 as <name>_a1), then a24x_read.py. env TAG (output name).
set -eo pipefail
SV=/scratch/pa2753/synvid; A=$SV/a25/runs; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export PYTHONNOUSERSITE=1 DASR_SRC=$D/code/hpc/third_party/dasr_metrics HF_HUB_OFFLINE=1 PYTHONPATH=$SV/a25/pylib
TAG=${TAG:?}; ROLES="a20_home a19_s3_oov a19_s3_test a19_s3ov_test a21_v34_test t_val65"; PREDS=""; NJ="{"
add() { local n=$1 d=$2 al=${3:-0.75}; [ -f $d/a$al/evaluation/a20_home.predictions.json ] || return 0
  for r in $ROLES; do PREDS="$PREDS $n=$d/a$al/evaluation/$r.predictions.json"; done; NJ="$NJ\"$n\": \"$d\","; }
add stock $A/T0/soup; add T0t $A/T0t/soup; add T0tR2 $A/T0t/soupR2; add T0tR3 $A/T0tR3/soup; add T0tR4 $A/T0tR4/soup
add T0t8 $A/T0t/soup8; add D30_1k2 $A/D30_1k2/soup; add D10_1k2 $A/D10_1k2/soup; add D30_1k2R2 $A/D30_1k2/soupR2
add W1 $A/W1/lam50; add W1_l03 $A/W1/lam30; add W1R2 $A/W1/lam50R2   # l05 / l03 = bug rows (lam 0.05 / 0.03), PLAN 7.24.9
for n in T0_nophoto T0_lr1 T0_lr4 D30_lr1 D30_lr4 D30_fzE D30_fz D30_tail Lph T0_2k1 T0_3k D30_1k2_3k D18_1k2 D30_5k_3k; do
  add $n $A/$n/soup; add ${n}R2 $A/$n/soupR2
done
for n in T0_lr1 T0_lr4 D30_lr1 D30_lr4; do add ${n}_a1 $A/$n/soup 1.0; done
NJ="${NJ%,}}"; echo "$NJ" > $SV/a24x/read/names_$TAG.json; echo "names: $NJ"
nvidia-smi --query-gpu=name --format=csv,noheader
$SV/envs/latentsync/bin/python $SV/a23/code/a23_chain.py --tag $TAG --dtype fp32 --preds $PREDS
$SV/envs/latentsync/bin/python $SV/a24x/code/a24x_read.py --chain $SV/a23/score/$TAG.json --names $SV/a24x/read/names_$TAG.json
echo "a24x read $TAG done $(date)"
