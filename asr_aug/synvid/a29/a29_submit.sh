#!/bin/bash
# PLAN 7.29 launcher (Torch login node, sbatch only). prep (CPU) -> 56 trainings (7 LODO folds L0-L6 + 7 matched random folds
# R0-R6, seeds 1/3/7/42) -> 14 soups (each after its 4 seeds) -> readout (after all soups). env ACC (GPU account), CACC (CPU).
# Replication (seeds 2/4/5/6, NAME=soupR2, LODO only) is NOT submitted here: only on a screen pass (a29_rep.sh).
set -euo pipefail
SV=/scratch/pa2753/synvid; W=$SV/a29; L=$W/launch_log.txt; mkdir -p $W/logs
ACC=${ACC:?}; CACC=${CACC:?}; PRE="--comment=preemption=yes;requeue=true"; KD="--kill-on-invalid-dep=yes"; G='--constraint=a100|h100|h200'
p=$(sbatch --parsable -A $CACC --cpus-per-task=2 --mem=8G --time=0:20:00 -J a29_prep -o $W/logs/%x_%j.out \
  --wrap "PYTHONNOUSERSITE=1 $SV/envs/latentsync/bin/python $W/code/a29_prep.py"); echo "$(date) a29 prep $p ($CACC)" | tee -a $L
soups=""
for GRP in L R; do for k in 0 1 2 3 4 5 6; do
  ARM=$GRP$k; deps=""
  for s in 1 3 7 42; do
    j=$(sbatch --parsable -A $ACC "$PRE" "$G" $KD -d afterok:$p -J a29_${ARM}_s$s --export=ALL,ARM=$ARM,FOLD=$ARM,SEED=$s $W/code/a29_t.sbatch)
    deps="$deps:$j"
  done
  q=$(sbatch --parsable -A $ACC "$PRE" "$G" $KD -d afterok$deps -J a29_${ARM}_soup --export=ALL,ARM=$ARM,SEEDS="1 3 7 42",NAME=soup $W/code/a29_soup.sbatch)
  echo "$ARM seeds${deps//:/ } soup $q" | tee -a $L; soups="$soups:$q"
done; done
r=$(TAG=a29_r1 sbatch --parsable -A $ACC "$PRE" "$G" $KD -d afterok$soups --export=ALL $W/code/a29_read.sbatch)
echo "readout a29_r1 $r ($ACC) $(date)" | tee -a $L
