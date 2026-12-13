#!/bin/bash
# PLAN 7.31.6b: LX folds $KS (default 4 5 6; 4 trainings + soup each) on BigPurple (Torch starved them 14 h at Reason=Priority). Same recipe as Torch
# a31/code/a29s_t.sbatch = BigPurple a29/code/bp29s_t.sbatch (trainer md5 75723d84 on both); SYN = BigPurple copies of the Torch pools
# (md5-checked), npz under the mirror (DATA_REMAP). Run on BigPurple. Ids -> a31/launch_LX_bp.txt.
set -euo pipefail
SV=/gpfs/scratch/pa2753/synvid; L=$SV/a31/launch_LX_bp.txt; cd $SV; mkdir -p a29/logs
for k in ${KS:-4 5 6}; do
  case $k in 0|1|4) SYN=$SV/a25/man/x1200_v7x2.jsonl;; *) SYN=$SV/a25/man/x1200_v7x1.jsonl;; esac; tj=""
  for s in 1 3 7 42; do
    t=$(sbatch --parsable -J a31_LX${k}_s$s --exclude=a100-4023 --export=ALL,ARM=LX$k,FOLD=L$k,SEED=$s,SYN=$SYN a29/code/bp29s_t.sbatch); tj="$tj:$t"
  done
  sp=$(sbatch --parsable -J a31_LX${k}_soup --exclude=a100-4023 -d afterok$tj --export=ALL,ARM=LX$k,NAME=soup,SEEDS="1 3 7 42" a29/code/bp29_soup.sbatch)
  echo "LX$k L$k syn=$(basename $SYN) train$tj soup $sp $(date)" | tee -a $L
done
