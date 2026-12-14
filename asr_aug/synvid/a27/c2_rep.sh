#!/bin/bash
# PLAN 7.27 C2 replication launcher (Torch login node; run ONLY if c2_read printed a screen pass for H). Same corpora
# (a25/man/x1200_v7h1/2.jsonl, same frames, same generation draw) and same flags as c2_submit.sh; only the training seeds
# change (2/4/5/6) -> soupR2 per fold -> readout TAG=c2_rep with R2REQ=1 (C2_F1R2 / C2_F2R2 required). So a confirmation covers
# training-seed noise, not corpus-level noise (generation seed, frame-to-sentence assignment). Disk gate first (7.24a).
# env TACC. Ids -> a27/launch_log.txt.
set -euo pipefail
SV=/scratch/pa2753/synvid; L=$SV/a27/launch_log.txt; TACC=${TACC:?}
PRE="--comment=preemption=yes;requeue=true"; CON="--constraint=a100|h100|h200"; KD="--kill-on-invalid-dep=yes"
DF="TRAINER=d,LR=2e-5,UPDATES=1000,WARMUP=100,EVAL_EVERY=100,SHARE=0.30,SYN_END=0,FREEZE=none,PHOTO=on"
grep -q '"verdict": "screen pass' $SV/a27/read/c2_read_c2_main.json || { echo "no screen pass in c2_read_c2_main.json: no replication"; exit 2; }
myquota 2>/dev/null | grep -i scratch || true
soups=""
for f in 1 2; do
  [ -f $SV/a25/man/x1200_v7h$f.jsonl ] || { echo "missing corpus F$f"; exit 2; }
  for s in 2 4 5 6; do [ -e $SV/a25/runs/C2_F$f/seed$s ] && { echo "C2_F$f seed$s exists"; exit 2; }; done
  tj=""
  for s in 2 4 5 6; do
    t=$(sbatch --parsable -A $TACC "$PRE" $CON -t 3:00:00 -J a27_C2_F${f}_s$s --export=ALL,ARM=C2_F$f,SEED=$s,$DF,SYN=$SV/a25/man/x1200_v7h$f.jsonl \
        $SV/a24x/code/t.sbatch)
    echo "rep F$f train s$s $t" | tee -a $L; tj="$tj:$t"
  done
  sp=$(sbatch --parsable -A $TACC "$PRE" $CON $KD -d afterok$tj -J a27_C2_F${f}_soupR2 --export=ALL,ARM=C2_F$f,NAME=soupR2,SEEDS="2 4 5 6",ALPHAS=0.75 \
       $SV/a24x/code/soup.sbatch)
  echo "rep F$f soupR2 $sp" | tee -a $L; soups="$soups:$sp"
done
r=$(TAG=c2_rep R2REQ=1 sbatch --parsable -A $TACC "$PRE" $CON $KD --requeue -d afterok$soups --export=ALL $SV/a27/code/c2_read.sbatch)
echo "rep readout c2_rep $r ($TACC) $(date)" | tee -a $L
