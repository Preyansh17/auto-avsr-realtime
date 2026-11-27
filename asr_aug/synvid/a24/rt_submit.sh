#!/bin/bash
# A24 7.15 arm c4rt: retime the c4s100 training clips (retime.py) once their manifest exists, then the same 5-seed screen
# and score as s100_submit.sh. Run on the Torch login node.
# usage: env SRC=c4s100 DST=c4rt AFTER=<job id that writes a21/man/$SRC.jsonl> bash rt_submit.sh
set -euo pipefail
SV=/scratch/pa2753/synvid; A=$SV/a24; SRC=${SRC:?}; DST=${DST:?}; AFTER=${AFTER:?}
TACC=${TACC:-torch_pr_39_general}; CACC=${CACC:-torch_pr_60_general}; PRE="--comment=preemption=yes;requeue=true"
[ -e $SV/a21/man/$DST.jsonl ] && { echo "manifest $DST exists"; exit 2; }
r=$(sbatch --parsable --dependency=afterok:$AFTER --job-name=a24_rt_$DST --account=$CACC "$PRE" --cpus-per-task=8 --mem=16G \
    --time=1:00:00 --output=$A/logs/%x_%j.out \
    --wrap="export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8; $SV/envs/usr2/bin/python $A/code/retime.py $SRC $DST")
t=""
for s in 1 2 3 4 5; do
  j=$(sbatch --parsable --dependency=afterok:$r --job-name=a21_${DST}_s$s --account=$TACC "$PRE" --constraint="a100|h100|h200|l40s" \
      --export=ALL,SEED=$s,ARM=$DST,RUNS=runs2 $SV/a21/code/a21_run.sbatch); t="$t:$j"
done
c=$(sbatch --parsable --dependency=afterok${t} --job-name=a24_s100_score_$DST --account=$CACC "$PRE" --cpus-per-task=2 --mem=8G \
    --time=0:30:00 --output=$A/logs/%x_%j.out \
    --wrap="cd $SV/a21 && A21_RUNS=runs2 $SV/envs/usr2/bin/python $SV/a21/code/a21_score.py $DST")
echo "a24_rt $DST from $SRC $(date +%F) retime $r train${t//:/ } score $c" | tee -a $A/jobs.txt
