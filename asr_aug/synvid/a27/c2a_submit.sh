#!/bin/bash
# PLAN 7.27a A1: C2 at 10 % share (C2s10_F1 / F2, seeds 1/3/7/42 -> soup) + control D10_1k2 seeds 2/4/5/6 -> soupR2,
# readout TAG=c2s10_main (ARM=C2s10 CTL=D10_1k2). env TACC. Ids -> a27/launch_log.txt.
set -euo pipefail
SV=/scratch/pa2753/synvid; L=$SV/a27/launch_log.txt; TACC=${TACC:?}
PRE="--comment=preemption=yes;requeue=true"; CON="--constraint=a100|h100|h200"; KD="--kill-on-invalid-dep=yes"
DF="TRAINER=d,LR=2e-5,UPDATES=1000,WARMUP=100,EVAL_EVERY=100,SHARE=0.10,SYN_END=0,FREEZE=none,PHOTO=on"
soups=""
for s in 2 4 5 6; do [ -e $SV/a25/runs/D10_1k2/seed$s ] && { echo "D10_1k2 seed$s exists"; exit 2; }; done
tj=""
for s in 2 4 5 6; do
  t=$(sbatch --parsable -A $TACC "$PRE" $CON -t 3:00:00 -J a27a_D10_1k2_s$s --export=ALL,ARM=D10_1k2,SEED=$s,$DF,SYN=$SV/a25/man/x1200_v7.jsonl $SV/a24x/code/t.sbatch)
  echo "7.27a A1 control D10_1k2 s$s $t" | tee -a $L; tj="$tj:$t"
done
c=$(sbatch --parsable -A $TACC "$PRE" $CON $KD -d afterok$tj -J a27a_D10_1k2_soupR2 --export=ALL,ARM=D10_1k2,NAME=soupR2,SEEDS="2 4 5 6",ALPHAS=0.75 $SV/a24x/code/soup.sbatch)
echo "7.27a A1 control D10_1k2 soupR2 $c" | tee -a $L; soups=":$c"
for f in 1 2; do
  for s in 1 3 7 42; do [ -e $SV/a25/runs/C2s10_F$f/seed$s ] && { echo "C2s10_F$f seed$s exists"; exit 2; }; done
  tj=""
  for s in 1 3 7 42; do
    t=$(sbatch --parsable -A $TACC "$PRE" $CON -t 3:00:00 -J a27a_C2s10_F${f}_s$s --export=ALL,ARM=C2s10_F$f,SEED=$s,$DF,SYN=$SV/a25/man/x1200_v7h$f.jsonl $SV/a24x/code/t.sbatch)
    echo "7.27a A1 C2s10_F$f s$s $t" | tee -a $L; tj="$tj:$t"
  done
  sp=$(sbatch --parsable -A $TACC "$PRE" $CON $KD -d afterok$tj -J a27a_C2s10_F${f}_soup --export=ALL,ARM=C2s10_F$f,NAME=soup,SEEDS="1 3 7 42",ALPHAS=0.75 $SV/a24x/code/soup.sbatch)
  echo "7.27a A1 C2s10_F$f soup $sp" | tee -a $L; soups="$soups:$sp"
done
r=$(sbatch --parsable -A $TACC "$PRE" $CON $KD --requeue -d afterok$soups --export=ALL,TAG=c2s10_main,ARM=C2s10,CTL=D10_1k2 $SV/a27/code/c2_read.sbatch)
echo "7.27a A1 readout c2s10_main $r ($TACC) $(date)" | tee -a $L
