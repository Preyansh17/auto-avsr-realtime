#!/bin/bash
# PLAN 7.31.6 C2X launcher (Torch login node, sbatch only). = a27/c2_submit.sh generation half with the S8c LoRA:
#   prep (CPU: x-fixed R-rule frames, QA stop, items) -> per fold f in 1 2: 12 V7 generation chunks (a24 gate.sbatch, NOSCORE=1,
#   seed 1 then seed-2 retry, LoRA = a26/s8c/train step_02000 at 1.0) -> 12 manifests (a21_post.py train xg_v7x<f>_c<k>) ->
#   merge (c2x_merge.py f; QA stop kept < 60 %). Trainings are launched separately (BigPurple, 7.29 LODO base, after the merge).
# BigPurple may generate seed-1 clips for the same chunks (bp_gen_x.sbatch); the Torch gate job skips seed-1 clips already in raw/.
# env GACC1 GACC2 (generation accounts), CACC (CPU account). Ids -> a31/c2x/launch_log.txt.
set -euo pipefail
SV=/scratch/pa2753/synvid; A=$SV/a24; X=$SV/a31/c2x/x; L=$SV/a31/c2x/launch_log.txt; mkdir -p $SV/a31/logs $X
GACC1=${GACC1:?}; GACC2=${GACC2:?}; CACC=${CACC:?}
PRE="--comment=preemption=yes;requeue=true"; CON="--constraint=a100|h100|h200"; KD="--kill-on-invalid-dep=yes"
LORA="--lora $SV/a26/s8c/train/checkpoints/step_02000/weights.safetensors 1.0"; test -s $SV/a26/s8c/train/checkpoints/step_02000/weights.safetensors
export PIPE=one A21_PROMPT_PREFIX="semg3person " LTX_EXTRA="$LORA"
p=$(sbatch --parsable --account=$CACC $SV/a31/code/c2x_prep.sbatch)
echo "$(date) a31 C2X prep $p (CPU, $CACC)" | tee -a $L
for f in 1 2; do
  ga=GACC$f; ga=${!ga}; mans=""
  for k in $(seq 0 11); do
    c=$(printf c%02d $k); IT=$X/items_F${f}_$c; OUTD=$X/gen_F${f}_$c
    g=$(env A21_ITEMS=$IT A21_G=$OUTD SEED=1 NOSCORE=1 sbatch --parsable --job-name=a31x_g_F${f}_$c --account=$ga "$PRE" $CON \
        --requeue --time=10:00:00 $KD --dependency=afterok:$p --output=$SV/a31/logs/%x_%j.out --export=ALL $A/code/gate.sbatch)
    m=$(sbatch --parsable $KD --dependency=afterok:$g --job-name=a31x_man_F${f}_$c --account=$CACC "$PRE" --cpus-per-task=2 --mem=8G \
        --time=0:20:00 --output=$SV/a31/logs/%x_%j.out \
        --wrap="export PYTHONNOUSERSITE=1 A21_ITEMS=$IT; $SV/envs/usr2/bin/python $SV/a21/code/a21_post.py $OUTD train xg_v7x${f}_$c")
    echo "F$f $c gen $g ($ga) man $m" | tee -a $L; mans="$mans:$m"
  done
  mg=$(sbatch --parsable $KD --dependency=afterok$mans --job-name=a31x_merge_F$f --account=$CACC "$PRE" --cpus-per-task=1 --mem=4G \
       --time=0:10:00 --output=$SV/a31/logs/%x_%j.out --wrap="$SV/envs/usr2/bin/python $SV/a31/code/c2x_merge.py $f")
  echo "F$f merge $mg" | tee -a $L
done
echo "env PIPE=$PIPE prefix='$A21_PROMPT_PREFIX' LTX_EXTRA='$LTX_EXTRA' $(date)" >> $L
