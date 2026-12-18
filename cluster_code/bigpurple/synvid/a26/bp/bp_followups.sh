#!/bin/bash
# PLAN 7.29.5 / 7.27a on BigPurple: 7.29 LODO replication (L0-L6 seeds 2/4/5/6 -> soupR2) + 7.27a A1 (C2s10 + D10_1k2 R2) + A2 (C2 R2).
set -euo pipefail
SV=/gpfs/scratch/pa2753/synvid; B=$SV/a26/bp; W=$SV/a29; L=$SV/followups_bp_launch.txt
for k in 0 1 2 3 4 5 6; do ARM=L$k; d=""
  for s in 2 4 5 6; do j=$(sbatch --parsable -p a100_short --requeue -J a29_${ARM}_s$s --output=$W/logs/%x_%j.out --export=ALL,ARM=$ARM,FOLD=$ARM,SEED=$s $W/code/bp29_t.sbatch); d="$d:$j"; done
  q=$(sbatch --parsable -p a100_short --requeue -d afterok$d --kill-on-invalid-dep=yes -J a29_${ARM}_soupR2 --output=$W/logs/%x_%j.out --export=ALL,ARM=$ARM,SEEDS="2 4 5 6",NAME=soupR2 $W/code/bp29_soup.sbatch)
  echo "7.29 rep $ARM seeds${d//:/ } soupR2 $q" | tee -a $L
done
t() { sbatch --parsable -p a100_short --requeue -t 3:00:00 -J $1 --output=$B/logs/%x_%j.out --export=ALL,ARM=$2,SEED=$3,TRAINER=d,LR=2e-5,UPDATES=1000,WARMUP=100,EVAL_EVERY=100,SHARE=$4,SYN=$5,SYN_END=0,FREEZE=none,PHOTO=on,XJ=none $B/bp_t.sbatch; }
sp() { sbatch --parsable -p a100_short --requeue -d afterok$1 --kill-on-invalid-dep=yes -J $2 --output=$B/logs/%x_%j.out --export=ALL,ARM=$3,NAME=$4,SEEDS="$5",ALPHAS=0.75 $B/bp_soup.sbatch; }
M=$SV/a25/man
d=""; for s in 2 4 5 6; do d="$d:$(t a27a_D10_1k2_s$s D10_1k2 $s 0.10 $M/x1200_v7.jsonl)"; done
echo "7.27a A1 D10_1k2 seeds${d//:/ } soupR2 $(sp $d a27a_D10_1k2_soupR2 D10_1k2 soupR2 '2 4 5 6')" | tee -a $L
for f in 1 2; do
  d=""; for s in 1 3 7 42; do d="$d:$(t a27a_C2s10_F${f}_s$s C2s10_F$f $s 0.10 $M/x1200_v7h$f.jsonl)"; done
  echo "7.27a A1 C2s10_F$f seeds${d//:/ } soup $(sp $d a27a_C2s10_F${f}_soup C2s10_F$f soup '1 3 7 42')" | tee -a $L
  d=""; for s in 2 4 5 6; do d="$d:$(t a27a_C2_F${f}_s$s C2_F$f $s 0.30 $M/x1200_v7h$f.jsonl)"; done
  echo "7.27a A2 C2_F$f seeds${d//:/ } soupR2 $(sp $d a27a_C2_F${f}_soupR2 C2_F$f soupR2 '2 4 5 6')" | tee -a $L
done
