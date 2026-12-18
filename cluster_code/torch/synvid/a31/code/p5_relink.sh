#!/bin/bash
# PLAN 7.31.8b/c: resubmit dead P5 chunks $KS (gen + man), then merge on ALL pending P5 man
# jobs, then D30_5k_3k (4 seeds + soup + a24x read a31_p5) and LP0-6 (+ soups + a29_read a31_lp). Ids -> a31/p5/launch_log.txt.
set -euo pipefail
SV=/scratch/pa2753/synvid; A=$SV/a24; P=$SV/a31/p5; L=$P/launch_log.txt; PY=$SV/envs/usr2/bin/python; ACC=torch_pr_39_general
PRE="--comment=preemption=yes;requeue=true"; CON="--constraint=a100|h100|h200"; KD="--kill-on-invalid-dep=yes"
export PIPE=one A21_PROMPT_PREFIX="semg3person " LTX_EXTRA="--lora $A/s8/train_iphone/checkpoints/step_02000/weights.safetensors 1.0"
echo "$(date) 7.31.8 relink KS=$KS" >> $L
for k in ${KS:?}; do
  c=c$k; IT=$P/items_${c}_v7; OUTD=$P/gen_$c
  squeue -u pa2753 -h -o %j | grep -qx a31p5_g_$c && { echo "$c already queued"; continue; }
  g=$(env A21_ITEMS=$IT A21_G=$OUTD SEED=1 NOSCORE=1 sbatch --parsable --job-name=a31p5_g_$c --account=$ACC "$PRE" $CON --requeue \
      --time=10:00:00 $KD --output=$SV/a31/logs/%x_%j.out --export=ALL $A/code/gate.sbatch)
  m=$(sbatch --parsable $KD --dependency=afterok:$g --job-name=a31p5_man_$c --account=$ACC "$PRE" --cpus-per-task=2 --mem=8G \
      --time=0:20:00 --output=$SV/a31/logs/%x_%j.out --wrap="export PYTHONNOUSERSITE=1 A21_ITEMS=$IT; $PY $SV/a21/code/a21_post.py $OUTD train xg_v7p5_$c")
  echo "$c gen $g man $m (resubmit)" | tee -a $L
done
mans=$(squeue -u pa2753 -h -o "%i %j" | awk '$2 ~ /^a31p5_man_c/ {printf ":%s", $1}'); nm=$(echo "$mans" | tr ':' '\n' | grep -c .)
[ "$nm" = 37 ] || { echo "expected 37 pending man jobs, got $nm"; exit 2; }
mg=$(sbatch --parsable $KD --dependency=afterok$mans --job-name=a31p5_merge --account=$ACC "$PRE" --cpus-per-task=1 --mem=4G \
     --time=0:10:00 --output=$SV/a31/logs/%x_%j.out --wrap="$PY $SV/a31/code/p5_merge.py")
echo "merge $mg after $nm man jobs" | tee -a $L
cd $SV; tj=""
for s in 1 3 7 42; do j=$(sbatch --parsable -A $ACC "$PRE" $CON $KD -t 6:00:00 -d afterok:$mg -J a31p5_D30_5k_3k_s$s --export=ALL,ARM=D30_5k_3k,SEED=$s,TRAINER=d,LR=2e-5,UPDATES=3000,WARMUP=100,EVAL_EVERY=100,SHARE=0.30,SYN=$SV/a25/man/x5k_v7.jsonl,SYN_END=0,FREEZE=none,PHOTO=on a24x/code/t.sbatch); tj="$tj:$j"; done
sp=$(sbatch --parsable -A $ACC "$PRE" $CON $KD -d afterok$tj -J a31p5_D30_5k_3k_soup --export=ALL,ARM=D30_5k_3k,SEEDS="1 3 7 42",NAME=soup,ALPHAS=0.75 a24x/code/soup.sbatch)
rd=$(TAG=a31_p5 sbatch --parsable -A $ACC "$PRE" $CON $KD -d afterok:$sp --export=ALL a24x/code/read.sbatch)
echo "D30_5k_3k train$tj soup $sp read a31_p5 $rd" | tee -a $L
echo "$(date) LP resubmit (7.31.8b)" >> a31/launch_LP.txt
ACC=$ACC G=LP AFTER=$mg a31/code/l_submit.sh | tail -1
soups=$(tail -8 a31/launch_LP.txt | grep -o "soup [0-9]*" | awk '{printf ":%s", $2}')
r=$(TAG=a31_lp sbatch --parsable -A $ACC "$PRE" $CON $KD -d afterok$soups --export=ALL a29/code/a29_read.sbatch); echo "readout a31_lp $r after$soups" | tee -a a31/launch_LP.txt
