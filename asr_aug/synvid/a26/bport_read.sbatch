#!/bin/bash
#SBATCH --job-name=a26_bport_read
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=6:00:00
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --output=/scratch/pa2753/synvid/a26/logs/%x_%j.out
# PLAN 7.26b B-port readout (Torch): one a23_chain.py fp32 run over stock, the four Torch T0 soups, TRall, TRallR2, TRallx4,
# every B_<arm> soup (required: all 15 B soups + TRallR2; R arms also a1.0 as <name>_a1) and every T0-base 7.24 soup that
# exists (cross-base, descriptive), then bport_read.py. B soups are trained and evaluated on BigPurple and relayed here
# (eval files only) by bp_relay.sh. env TAG (output name).
set -eo pipefail
SV=/scratch/pa2753/synvid; A=$SV/a25/runs; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export PYTHONNOUSERSITE=1 DASR_SRC=$D/code/hpc/third_party/dasr_metrics HF_HUB_OFFLINE=1 PYTHONPATH=$SV/a25/pylib
TAG=${TAG:?}; ROLES="a20_home a19_s3_oov a19_s3_test a19_s3ov_test a21_v34_test t_val65"; PREDS=""; NJ="{"; MISS=0
add() { local n=$1 d=$2 al=${3:-0.75} req=${4:-0}; if [ ! -f $d/a$al/evaluation/a20_home.predictions.json ]; then
    [ $req = 1 ] && { echo "missing required $n ($d)"; MISS=1; }; return 0; fi
  for r in $ROLES; do PREDS="$PREDS $n=$d/a$al/evaluation/$r.predictions.json"; done; NJ="$NJ\"$n\": \"$d\","; }
add stock $A/T0/soup; add T0t $A/T0t/soup; add T0tR2 $A/T0t/soupR2; add T0tR3 $A/T0tR3/soup; add T0tR4 $A/T0tR4/soup
add TRall $A/TRall/soup 0.75 1; add TRallR2 $A/TRallR2/soup 0.75 1; add TRallx4 $A/TRallx4/soup
for n in T0_nophoto T0_lr1 T0_lr4 D30_lr1 D30_lr4 D30_fzE D30_fz D30_tail T0_2k1 T0_3k D30_1k2_3k D30_1k2; do
  add B_$n $A/B_$n/soup 0.75 1; add $n $A/$n/soup
done
add B_T0_3kR2 $A/B_T0_3k/soupR2 0.75 1; add T0_3kR2 $A/T0_3k/soupR2
# screen-pass replications (bp_rep.sh, seeds 2/4/5/6): bport_read.py confirm() reads B_<arm>R2; required for arms in R2REQ
# (set by bp_relay_rep.sh), so a replication readout can never exit 0 without its R2 soup
for n in T0_nophoto D30_fzE D30_fz D30_tail D30_1k2; do q=0; case " ${R2REQ:-} " in *" $n "*) q=1;; esac; add B_${n}R2 $A/B_$n/soupR2 0.75 $q; done
for n in T0_lr1 T0_lr4 D30_lr1 D30_lr4; do add B_${n}_a1 $A/B_$n/soup 1.0 1; done
[ $MISS = 0 ] || exit 2
NJ="${NJ%,}}"; mkdir -p $SV/a26/read; echo "$NJ" > $SV/a26/read/names_$TAG.json; echo "names: $NJ"
nvidia-smi --query-gpu=name --format=csv,noheader
$SV/envs/latentsync/bin/python $SV/a23/code/a23_chain.py --tag $TAG --dtype fp32 --preds $PREDS
$SV/envs/latentsync/bin/python $SV/a26/code/bport_read.py --chain $SV/a23/score/$TAG.json --names $SV/a26/read/names_$TAG.json
echo "a26 bport read $TAG done $(date)"
