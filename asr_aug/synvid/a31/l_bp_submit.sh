#!/bin/bash
# PLAN 7.31.6b / 7.31.8d: LODO-base + 10 % synthetic arms on BigPurple (bp29s_t.sbatch = Torch a29s_t.sbatch, trainer md5 75723d84).
# env G = LX | LP, KS (folds, default 0-6). LX: held-out F1 days (L0 L1 L4) -> x1200_v7x2, else x1200_v7x1. LP: x5k_v7 for every fold
# (MacBook first frames, no day-fold rule). PLAN 8.3 / 8.3.9: LV (x1200_v5h), LVs (x400_v5h), LSs (x400_v7h), LX fold rule. Run on BigPurple. Ids -> a31/launch_<G>_bp.txt.
set -euo pipefail
SV=/gpfs/scratch/pa2753/synvid; G=${G:?}; L=$SV/a31/launch_${G}_bp.txt; cd $SV; mkdir -p a29/logs
for k in ${KS:-0 1 2 3 4 5 6}; do
  case $G in
    LX) case $k in 0|1|4) SYN=$SV/a25/man/x1200_v7x2.jsonl;; *) SYN=$SV/a25/man/x1200_v7x1.jsonl;; esac;;
    LP) SYN=$SV/a25/man/x5k_v7.jsonl;;
    LV|LVs|LSs) n=x1200_v5h; [ $G = LVs ] && n=x400_v5h; [ $G = LSs ] && n=x400_v7h  # PLAN 8.3.3 / 8.3.9 (LX fold rule)
       case $k in 0|1|4) SYN=$SV/a25/man/${n}2.jsonl;; *) SYN=$SV/a25/man/${n}1.jsonl;; esac;;
    *) echo "bad G"; exit 2;;
  esac
  [ -s $SYN ] || { echo "no $SYN"; exit 2; }; tj=""
  for s in 1 3 7 42; do
    t=$(sbatch --parsable -J a31_${G}${k}_s$s --exclude=a100-4023 --export=ALL,ARM=$G$k,FOLD=L$k,SEED=$s,SYN=$SYN a29/code/bp29s_t.sbatch); tj="$tj:$t"
  done
  sp=$(sbatch --parsable -J a31_${G}${k}_soup --exclude=a100-4023 -d afterok$tj --export=ALL,ARM=$G$k,NAME=soup,SEEDS="1 3 7 42" a29/code/bp29_soup.sbatch)
  echo "$G$k L$k syn=$(basename $SYN) train$tj soup $sp $(date)" | tee -a $L
done
