#!/bin/bash
# A24 7.17 dose ladder chain on Torch (run from /scratch/pa2753/synvid/a24 on the login node):
# 8 generation chunks (gate.sbatch NOSCORE=1, V4 settings) -> per-chunk manifest (a21_post.py train v4new_c<k>)
# -> merge (dose_merge.py: v4s227, v4s570) -> 5 trainings per arm (a21_run.sbatch runs2). Scores are submitted by the
# laptop flow once all seeds are on Torch (trainings get BigPurple twins). Job ids -> a24/jobs.txt and stdout.
# PLAN 7.18: TRAIN=0 (default) = generation + manifests only; training moved onto Tianyu's split (a25_t.sbatch).
set -euo pipefail
SV=/scratch/pa2753/synvid; A=$SV/a24; D=$A/dose; C=8
GACC=${GACC:-torch_pr_60_general}; TACC=${TACC:-torch_pr_39_general}; CACC=${CACC:-torch_pr_60_general}; PRE="--comment=preemption=yes;requeue=true"
for a in v4s227 v4s570; do [ -e $SV/a21/man/$a.jsonl ] && { echo "manifest $a exists"; exit 2; }; done
export PIPE=one A21_PROMPT_PREFIX="semg3person "
export LTX_EXTRA="--lora $A/s8/train_iphone/checkpoints/step_02000/weights.safetensors 1.0 --video-cfg-guidance-scale 4.0"
mans=""
for k in $(seq 0 $((C - 1))); do
  g=$(env A21_ITEMS=$D/items_c$k A21_G=$D/gen_c$k SEED=1 NOSCORE=1 sbatch --parsable --job-name=a24_dose_c$k --account=$GACC "$PRE" \
      --constraint="a100|h100|h200" --time=10:00:00 --export=ALL $A/code/gate.sbatch)
  m=$(sbatch --parsable --dependency=afterok:$g --job-name=a24_dose_man_c$k --account=$CACC "$PRE" --cpus-per-task=2 --mem=8G \
      --time=0:20:00 --output=$A/logs/%x_%j.out \
      --wrap="export PYTHONNOUSERSITE=1 A21_ITEMS=$D/items_c$k; $SV/envs/usr2/bin/python $SV/a21/code/a21_post.py $D/gen_c$k train v4new_c$k")
  echo "gen_c$k $g man $m"; mans="$mans:$m"
done
mg=$(sbatch --parsable --dependency=afterok$mans --job-name=a24_dose_merge --account=$CACC "$PRE" --cpus-per-task=1 --mem=4G \
     --time=0:10:00 --output=$A/logs/%x_%j.out --wrap="$SV/envs/usr2/bin/python $A/code/dose_merge.py $C")
echo "merge $mg"
TRAIN=${TRAIN:-0}
[ "$TRAIN" = 1 ] && for arm in v4s227 v4s570; do t=""
  for s in 1 2 3 4 5; do
    j=$(sbatch --parsable --dependency=afterok:$mg --job-name=a21_${arm}_s$s --account=$TACC "$PRE" --constraint="a100|h100|h200|l40s" \
        --export=ALL,SEED=$s,ARM=$arm,RUNS=runs2 $SV/a21/code/a21_run.sbatch); t="$t $j"
  done
  echo "train $arm$t"
done
echo "a24_dose $(date +%F) gen/man chunks above, merge $mg; V4 settings: $LTX_EXTRA" >> $A/jobs.txt
