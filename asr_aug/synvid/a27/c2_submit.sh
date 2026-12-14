#!/bin/bash
# PLAN 7.27 C2 launcher (Torch login node, sbatch only). Chain:
#   prep (CPU: frames, QA stop, items) -> per fold f in 1 2: 12 V7 generation chunks (a24 gate.sbatch, NOSCORE=1, seed 1 then
#   seed-2 retry for label failures; same env as a22/g_submit.sh GEN=v7) -> 12 manifests (a21_post.py train xg_v7h<f>_c<k>)
#   -> merge (c2_merge.py f; QA stop kept < 60 %) -> 4 trainings ARM=C2_F<f> (a24x t.sbatch, D30_1k2 flags: d, 2e-5, 1000
#   updates, warmup 100, eval 100, share 0.30, SYN a25/man/x1200_v7h<f>.jsonl, no syn-end, no freeze, photo on), seeds
#   1/3/7/42 -> soup (a24x soup.sbatch, alpha 0.75) -> readout (c2_read.sbatch, after both soups and the control soupR2).
# Control replication (no dependency, starts now): ARM=D30_1k2 seeds 2/4/5/6 (same flags, SYN a25/man/x1200_v7.jsonl) ->
# soup NAME=soupR2; CTL = per-clip mean of D30_1k2 soup and soupR2. Every dependent job has --kill-on-invalid-dep=yes, so a
# QA stop (exit 3) clears everything behind it. Either fold's stop ends the arm (H needs both folds).
# env GACC1 GACC2 (generation account per fold), TACC (training / soup / readout account), CACC (CPU account). Ids -> a27/launch_log.txt.
set -euo pipefail
SV=/scratch/pa2753/synvid; A=$SV/a24; X=$SV/a27/x; L=$SV/a27/launch_log.txt; mkdir -p $SV/a27/logs $X
GACC1=${GACC1:?}; GACC2=${GACC2:?}; TACC=${TACC:?}; CACC=${CACC:?}
PRE="--comment=preemption=yes;requeue=true"; CON="--constraint=a100|h100|h200"; KD="--kill-on-invalid-dep=yes"
LORA="--lora $A/s8/train_iphone/checkpoints/step_02000/weights.safetensors 1.0"
export PIPE=one A21_PROMPT_PREFIX="semg3person " LTX_EXTRA="$LORA"
p=$(sbatch --parsable --account=$CACC $SV/a27/code/c2_prep.sbatch)
echo "$(date) a27 C2 prep $p (CPU, $CACC)" | tee -a $L
DF="TRAINER=d,LR=2e-5,UPDATES=1000,WARMUP=100,EVAL_EVERY=100,SHARE=0.30,SYN_END=0,FREEZE=none,PHOTO=on"
cj=""
for s in 2 4 5 6; do
  t=$(sbatch --parsable -A $TACC "$PRE" $CON -t 3:00:00 -J a27_D30_1k2_s$s --export=ALL,ARM=D30_1k2,SEED=$s,$DF,SYN=$SV/a25/man/x1200_v7.jsonl \
      $SV/a24x/code/t.sbatch)
  echo "control D30_1k2 s$s $t" | tee -a $L; cj="$cj:$t"
done
cs=$(sbatch --parsable -A $TACC "$PRE" $CON $KD -d afterok$cj -J a27_D30_1k2_soupR2 --export=ALL,ARM=D30_1k2,NAME=soupR2,SEEDS="2 4 5 6",ALPHAS=0.75 \
     $SV/a24x/code/soup.sbatch)
echo "control D30_1k2 soupR2 $cs" | tee -a $L
soups=":$cs"
for f in 1 2; do
  ga=GACC$f; ga=${!ga}; mans=""
  for k in $(seq 0 11); do
    c=$(printf c%02d $k); IT=$X/items_F${f}_$c; OUTD=$X/gen_F${f}_$c
    g=$(env A21_ITEMS=$IT A21_G=$OUTD SEED=1 NOSCORE=1 sbatch --parsable --job-name=a27_g_F${f}_$c --account=$ga "$PRE" $CON \
        --requeue --time=10:00:00 $KD --dependency=afterok:$p --output=$SV/a27/logs/%x_%j.out --export=ALL $A/code/gate.sbatch)
    m=$(sbatch --parsable $KD --dependency=afterok:$g --job-name=a27_man_F${f}_$c --account=$CACC "$PRE" --cpus-per-task=2 --mem=8G \
        --time=0:20:00 --output=$SV/a27/logs/%x_%j.out \
        --wrap="export PYTHONNOUSERSITE=1 A21_ITEMS=$IT; $SV/envs/usr2/bin/python $SV/a21/code/a21_post.py $OUTD train xg_v7h${f}_$c")
    echo "F$f $c gen $g ($ga) man $m" | tee -a $L; mans="$mans:$m"
  done
  mg=$(sbatch --parsable $KD --dependency=afterok$mans --job-name=a27_merge_F$f --account=$CACC "$PRE" --cpus-per-task=1 --mem=4G \
       --time=0:10:00 --output=$SV/a27/logs/%x_%j.out --wrap="$SV/envs/usr2/bin/python $SV/a27/code/c2_merge.py $f")
  echo "F$f merge $mg" | tee -a $L; tj=""
  for s in 1 3 7 42; do
    t=$(sbatch --parsable -A $TACC "$PRE" $CON $KD -t 3:00:00 -d afterok:$mg -J a27_C2_F${f}_s$s \
        --export=ALL,ARM=C2_F$f,SEED=$s,$DF,SYN=$SV/a25/man/x1200_v7h$f.jsonl \
        $SV/a24x/code/t.sbatch)
    echo "F$f train s$s $t" | tee -a $L; tj="$tj:$t"
  done
  sp=$(sbatch --parsable -A $TACC "$PRE" $CON $KD -d afterok$tj -J a27_C2_F${f}_soup --export=ALL,ARM=C2_F$f,NAME=soup,SEEDS="1 3 7 42",ALPHAS=0.75 \
       $SV/a24x/code/soup.sbatch)
  echo "F$f soup $sp" | tee -a $L; soups="$soups:$sp"
done
r=$(TAG=c2_main sbatch --parsable -A $TACC "$PRE" $CON $KD --requeue -d afterok$soups --export=ALL $SV/a27/code/c2_read.sbatch)
echo "readout c2_main $r ($TACC) $(date)" | tee -a $L
echo "env PIPE=$PIPE prefix='$A21_PROMPT_PREFIX' LTX_EXTRA='$LTX_EXTRA'" >> $L
