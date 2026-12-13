#!/bin/bash
# PLAN 7.31 LX / LH trainings on Torch (7.27a.2 A3 recipe, 10 %, seeds 1/3/7/42, soup 0.75). usage: G=LH|LX|LP AFTER=<jobid or empty> l_submit.sh
# Synthetic pool per fold (no frame / motion from the held-out day): held-out day in F1 (L0, L1, L4) -> fold-2 pool, in F2 (L2, L3, L5, L6)
# -> fold-1 pool. LH pools x1200_v7h<f>_hh, LX pools x1200_v7x<f>. 1-GPU jobs (fastest to schedule on a busy queue), preemptible + requeue.
set -euo pipefail
SV=/scratch/pa2753/synvid; L=$SV/a31/launch_${G:?}.txt; ACC=${ACC:-torch_pr_39_tandon_advanced}
PRE="--comment=preemption=yes;requeue=true"; CON="--constraint=a100|h100|h200"
KD="--kill-on-invalid-dep=yes"
[ -n "${PART:-}" ] && { PRE="--partition=$PART"; CON="--requeue"; }  # PLAN 7.31.8h: tandon partitions, not preemptible
DEP=""; [ -n "${AFTER:-}" ] && DEP="-d afterok:$AFTER"
case $G in LH) P1=$SV/a25/man/x1200_v7h1_hh.jsonl; P2=$SV/a25/man/x1200_v7h2_hh.jsonl;; LX) P1=$SV/a25/man/x1200_v7x1.jsonl; P2=$SV/a25/man/x1200_v7x2.jsonl;;
  LP) P1=$SV/a25/man/x5k_v7.jsonl; P2=$P1;; esac  # PLAN 7.31.8: MacBook frames, no day-fold rule
for k in 0 1 2 3 4 5 6; do
  case $k in 0|1|4) SYN=$P2;; *) SYN=$P1;; esac; tj=""
  for s in 1 3 7 42; do
    t=$(sbatch --parsable -A $ACC "$PRE" $CON $KD $DEP -J a31_${G}${k}_s$s --export=ALL,ARM=$G$k,FOLD=L$k,SEED=$s,SYN=$SYN $SV/a31/code/a29s_t.sbatch)
    tj="$tj:$t"
  done
  sp=$(sbatch --parsable -A $ACC "$PRE" $CON $KD -d afterok$tj -J a31_${G}${k}_soup --export=ALL,ARM=$G$k,NAME=soup,SEEDS="1 3 7 42" $SV/a29/code/a29_soup.sbatch)
  echo "$G$k L$k syn=$(basename $SYN) train$tj soup $sp" | tee -a $L
done
echo "$(date) $G submitted ($ACC)" >> $L
