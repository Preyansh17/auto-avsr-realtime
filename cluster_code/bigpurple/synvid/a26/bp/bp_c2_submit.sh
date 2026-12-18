#!/bin/bash
# PLAN 7.27.3: C2 trainings on BigPurple (bp_t.sbatch = a24x t.sbatch + BP header, XJ=none), D30_1k2 flags, then soups.
set -eo pipefail
SV=/gpfs/scratch/pa2753/synvid; B=$SV/a26/bp; L=$SV/a27_bp_launch.txt
DF="TRAINER=d,LR=2e-5,UPDATES=1000,WARMUP=100,EVAL_EVERY=100,SHARE=0.30,SYN_END=0,FREEZE=none,PHOTO=on,XJ=none"
for f in 1 2; do
  M=$SV/a25/man/x1200_v7h$f.jsonl; [ -f $M ] || { echo "no $M"; exit 2; }
  cj=""
  for s in 1 3 7 42; do
    j=$(sbatch --parsable -p a100_short --requeue -t 3:00:00 -J a27bp_C2_F${f}_s$s --output=$B/logs/%x_%j.out \
        --export=ALL,ARM=C2_F$f,SEED=$s,$DF,SYN=$M $B/bp_t.sbatch)
    echo "C2_F$f s$s $j" | tee -a $L; cj="$cj:$j"
  done
  k=$(sbatch --parsable -d afterok$cj --kill-on-invalid-dep=yes -J a27bp_C2_F${f}_soup \
      --export=ALL,ARM=C2_F$f,NAME=soup,SEEDS="1 3 7 42",ALPHAS=0.75 $B/bp_soup.sbatch)
  echo "C2_F$f soup $k" | tee -a $L
done
