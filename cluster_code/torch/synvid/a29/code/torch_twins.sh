#!/bin/bash
# 7.27.3 / 7.29.2 twins on Torch (BigPurple unreachable, Torch idle). First twin to start runs; the other is cancelled.
set -euo pipefail
SV=/scratch/pa2753/synvid; A=torch_pr_60_tandon_advanced; PRE="--comment=preemption=yes;requeue=true"; G='--constraint=a100|h100|h200'; KD="--kill-on-invalid-dep=yes"
DF="TRAINER=d,LR=2e-5,UPDATES=1000,WARMUP=100,EVAL_EVERY=100,SHARE=0.30,SYN_END=0,FREEZE=none,PHOTO=on"
L=$SV/a27/launch_log.txt
for f in 1 2; do d=""
  for s in 1 3 7 42; do
    j=$(sbatch --parsable -A $A "$PRE" "$G" -t 3:00:00 -J a27t_C2_F${f}_s$s --export=ALL,ARM=C2_F$f,SEED=$s,$DF,SYN=$SV/a25/man/x1200_v7h$f.jsonl $SV/a24x/code/t.sbatch); d="$d:$j"
  done
  k=$(sbatch --parsable -A $A "$PRE" "$G" $KD -d afterok$d -J a27t_C2_F${f}_soup --export=ALL,ARM=C2_F$f,NAME=soup,SEEDS="1 3 7 42",ALPHAS=0.75 $SV/a24x/code/soup.sbatch)
  echo "$(date) Torch twin C2_F$f seeds${d//:/ } soup $k ($A)" | tee -a $L
done
W=$SV/a29; L=$W/launch_log.txt
for k in 3 4 5 6; do ARM=R$k; d=""
  for s in 1 3 7 42; do
    j=$(sbatch --parsable -A $A "$PRE" "$G" -J a29t_${ARM}_s$s --export=ALL,ARM=$ARM,FOLD=$ARM,SEED=$s $W/code/a29_t.sbatch); d="$d:$j"
  done
  q=$(sbatch --parsable -A $A "$PRE" "$G" $KD -d afterok$d -J a29t_${ARM}_soup --export=ALL,ARM=$ARM,SEEDS="1 3 7 42",NAME=soup $W/code/a29_soup.sbatch)
  echo "$(date) Torch twin $ARM seeds${d//:/ } soup $q ($A)" | tee -a $L
done
