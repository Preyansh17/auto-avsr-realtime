#!/bin/bash
# PLAN 7.22 G: generate X[:1200] (a22/x/items_0_c00..c11, 100 items each) with the generator B picked, on Torch
# (run from /scratch/pa2753/synvid/a22 on the login node). Chain as a24/dose_submit.sh:
#   12 generation chunks (a24 gate.sbatch NOSCORE=1) -> per-chunk manifest (a21_post.py train xg_<GEN>_c<k>, whisper
#   label check + devcrop <= 5 % missing) -> merge (g_merge.py: a25/man/x532_<GEN>.jsonl = rows of X[:532],
#   a25/man/x1200_<GEN>.jsonl = rows of X[:1200]).
# GEN: c4 (S8b step 2000 at 1.0, one-stage, prefix) | v4 (c4 + video CFG 4) | v7 (c4 + artic prompt) | k1a (one-stage zero-shot)
# Chunks C0..C1 (default 0..11) so a BigPurple twin can take a range. Job ids -> a22/jobs.txt.
set -euo pipefail
SV=/scratch/pa2753/synvid; A=$SV/a24; G=$SV/a22; X=$G/x
GEN=${GEN:?c4|v4|v7|k1a}; C0=${C0:-0}; C1=${C1:-11}
GACC=${GACC:-torch_pr_39_general}; CACC=${CACC:-torch_pr_39_general}; PRE="--comment=preemption=yes;requeue=true"
LORA="--lora $A/s8/train_iphone/checkpoints/step_02000/weights.safetensors 1.0"
export PIPE=one A21_PROMPT_PREFIX="semg3person " LTX_EXTRA="$LORA"
case $GEN in
  c4) ;;
  v4) export LTX_EXTRA="$LORA --video-cfg-guidance-scale 4.0";;
  v7) ;;
  k1a) export A21_PROMPT_PREFIX="" LTX_EXTRA="";;
  *) echo "bad GEN $GEN"; exit 2;;
esac
mkdir -p $G/logs; mans=""
for k in $(seq $C0 $C1); do
  c=$(printf c%02d $k); IT=$X/items_0_$c
  if [ $GEN = v7 ]; then
    [ -s $X/items_0_${c}_v7/items.jsonl ] || $SV/envs/usr2/bin/python $A/code/s5_items.py $IT artic $X/items_0_${c}_v7 >/dev/null
    IT=$X/items_0_${c}_v7
  fi
  OUTD=$X/gen_${GEN}_$c
  g=$(env A21_ITEMS=$IT A21_G=$OUTD SEED=1 NOSCORE=1 sbatch --parsable --job-name=a22_g_${GEN}_$c --account=$GACC "$PRE" \
      --constraint="a100|h100|h200" --time=10:00:00 --export=ALL $A/code/gate.sbatch)
  m=$(sbatch --parsable --dependency=afterok:$g --job-name=a22_gman_${GEN}_$c --account=$CACC "$PRE" --cpus-per-task=2 --mem=8G \
      --time=0:20:00 --output=$G/logs/%x_%j.out \
      --wrap="export PYTHONNOUSERSITE=1 A21_ITEMS=$IT; $SV/envs/usr2/bin/python $SV/a21/code/a21_post.py $OUTD train xg_${GEN}_$c")
  echo "gen_$c $g man $m"; mans="$mans:$m"
done
if [ "$C0" = 0 ] && [ "$C1" = 11 ]; then
  mg=$(sbatch --parsable --dependency=afterok$mans --job-name=a22_g_merge_$GEN --account=$CACC "$PRE" --cpus-per-task=1 --mem=4G \
       --time=0:10:00 --output=$G/logs/%x_%j.out --wrap="$SV/envs/usr2/bin/python $G/code/g_merge.py $GEN")
  echo "merge $mg"
fi
echo "a22_g $(date +%F) GEN=$GEN chunks $C0-$C1 PIPE=$PIPE prefix='$A21_PROMPT_PREFIX' LTX_EXTRA='$LTX_EXTRA'" >> $G/jobs.txt
