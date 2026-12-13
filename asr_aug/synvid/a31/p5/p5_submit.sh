#!/bin/bash
# PLAN 7.31.8 P5 generation (Torch login node, sbatch only) = a22/g_submit.sh GEN=v7 on the P5 items: items (CPU) -> artic V7 items
# (s5_items.py) -> 38 chunks gate.sbatch (LTX-2.5 one-stage, S8b iPhone LoRA step 2000 at 1.0, prefix, SEED=1 + seed-2 retry, NOSCORE=1)
# -> a21_post.py train xg_v7p5_c<k> -> p5_merge.py. Accounts alternate between GACC1 / GACC2 by chunk. Ids -> a31/p5/launch_log.txt.
set -euo pipefail
SV=/scratch/pa2753/synvid; A=$SV/a24; P=$SV/a31/p5; L=$P/launch_log.txt; PY=$SV/envs/usr2/bin/python
GACC1=${GACC1:?}; GACC2=${GACC2:?}; CACC=${CACC:?}; C0=${C0:-0}; C1=${C1:-37}
PRE="--comment=preemption=yes;requeue=true"; CON="--constraint=a100|h100|h200"; KD="--kill-on-invalid-dep=yes"
LORA="--lora $A/s8/train_iphone/checkpoints/step_02000/weights.safetensors 1.0"; test -s $A/s8/train_iphone/checkpoints/step_02000/weights.safetensors
export PIPE=one A21_PROMPT_PREFIX="semg3person " LTX_EXTRA="$LORA"
it=$(sbatch --parsable --account=$CACC "$PRE" -J a31p5_items --cpus-per-task=4 --mem=16G --time=2:00:00 --output=$SV/a31/logs/%x_%j.out \
     --wrap="set -e; export PYTHONNOUSERSITE=1; $PY -I $SV/a31/code/p5_items.py 0 3800 100; for k in \$(seq -w 0 37); do $PY $A/code/s5_items.py $P/items_c\$k artic $P/items_c\${k}_v7 >/dev/null; done; ls -d $P/items_c*_v7 | wc -l")
echo "$(date) P5 items $it" | tee -a $L; mans=""
for k in $(seq $C0 $C1); do
  c=$(printf c%02d $k); IT=$P/items_${c}_v7; OUTD=$P/gen_$c; [ $((k % 2)) = 0 ] && ga=$GACC1 || ga=$GACC2
  g=$(env A21_ITEMS=$IT A21_G=$OUTD SEED=1 NOSCORE=1 sbatch --parsable --job-name=a31p5_g_$c --account=$ga "$PRE" $CON --requeue \
      --time=10:00:00 $KD --dependency=afterok:$it --output=$SV/a31/logs/%x_%j.out --export=ALL $A/code/gate.sbatch)
  m=$(sbatch --parsable $KD --dependency=afterok:$g --job-name=a31p5_man_$c --account=$CACC "$PRE" --cpus-per-task=2 --mem=8G \
      --time=0:20:00 --output=$SV/a31/logs/%x_%j.out \
      --wrap="export PYTHONNOUSERSITE=1 A21_ITEMS=$IT; $PY $SV/a21/code/a21_post.py $OUTD train xg_v7p5_$c")
  echo "$c gen $g ($ga) man $m" | tee -a $L; mans="$mans:$m"
done
mg=$(sbatch --parsable $KD --dependency=afterok$mans --job-name=a31p5_merge --account=$CACC "$PRE" --cpus-per-task=1 --mem=4G \
     --time=0:10:00 --output=$SV/a31/logs/%x_%j.out --wrap="$PY $SV/a31/code/p5_merge.py")
echo "merge $mg" | tee -a $L; echo "env PIPE=$PIPE prefix='$A21_PROMPT_PREFIX' LTX_EXTRA='$LTX_EXTRA' $(date)" >> $L
