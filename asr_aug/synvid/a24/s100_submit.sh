#!/bin/bash
# A24 7.14: downstream WER screen for one generator config. Run on the Torch login node from /scratch/pa2753/synvid/a24.
# usage: env ARM=<name> [ITEMS=<items dir>] PIPE=one A21_PROMPT_PREFIX="semg3person " LTX_EXTRA="--lora <ckpt> 1.0" [A21_AUTO_DUR=..] bash s100_submit.sh
# (generator settings pass through the environment, as submit_k.sh does, because LTX_EXTRA contains spaces)
# Chain (each step waits for the previous with afterok): S100 generation (gate.sbatch NOSCORE=1, seed 1 + retry seed 2)
# -> manifest a21/man/$ARM.jsonl (a21_post.py train) -> 5 training runs (a21_run.sbatch RUNS=runs2, seeds 1-5)
# -> score (A21_RUNS=runs2 a21_score.py $ARM). Job ids appended to a24/jobs.txt.
set -euo pipefail
SV=/scratch/pa2753/synvid; A=$SV/a24; ARM=${ARM:?}; ITEMS=${ITEMS:-$SV/a21/S100gen}; G=$A/s100/$ARM
GACC=${GACC:-torch_pr_60_general}; TACC=${TACC:-torch_pr_39_general}; CACC=${CACC:-torch_pr_60_general}
PRE="--comment=preemption=yes;requeue=true"
[ -e $SV/a21/man/$ARM.jsonl ] && { echo "manifest $ARM exists; pick another ARM name"; exit 2; }
mkdir -p $A/s100 $A/logs
g=$(env A21_ITEMS=$ITEMS A21_G=$G SEED=1 NOSCORE=1 sbatch --parsable --job-name=a24_s100_$ARM --account=$GACC "$PRE" \
    --constraint="a100|h100|h200" --time=10:00:00 --export=ALL $A/code/gate.sbatch)
m=$(sbatch --parsable --dependency=afterok:$g --job-name=a24_s100_man_$ARM --account=$CACC "$PRE" --cpus-per-task=2 --mem=8G \
    --time=0:20:00 --output=$A/logs/%x_%j.out \
    --wrap="export PYTHONNOUSERSITE=1 A21_ITEMS=$ITEMS; $SV/envs/usr2/bin/python $SV/a21/code/a21_post.py $G train $ARM")
t=""
for s in 1 2 3 4 5; do
  j=$(sbatch --parsable --dependency=afterok:$m --job-name=a21_${ARM}_s$s --account=$TACC "$PRE" --constraint="a100|h100|h200|l40s" \
      --export=ALL,SEED=$s,ARM=$ARM,RUNS=runs2 $SV/a21/code/a21_run.sbatch); t="$t:$j"
done
c=$(sbatch --parsable --dependency=afterok${t} --job-name=a24_s100_score_$ARM --account=$CACC "$PRE" --cpus-per-task=2 --mem=8G \
    --time=0:30:00 --output=$A/logs/%x_%j.out \
    --wrap="cd $SV/a21 && A21_RUNS=runs2 $SV/envs/usr2/bin/python $SV/a21/code/a21_score.py $ARM")
echo "a24_s100 $ARM $(date +%F) gen $g man $m train${t//:/ } score $c ITEMS=$ITEMS PIPE=${PIPE:-} PREFIX=${A21_PROMPT_PREFIX:-} LTX_EXTRA=${LTX_EXTRA:-} AUTO_DUR=${A21_AUTO_DUR:-}" | tee -a $A/jobs.txt
