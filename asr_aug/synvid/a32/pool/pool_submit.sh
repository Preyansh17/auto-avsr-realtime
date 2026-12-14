#!/bin/bash
# PLAN 8.3 LV pool launcher (Torch login node, sbatch only). items (pool_items.py, seconds) -> per fold f, chunk k: generation
# (a24 gate.sbatch, NOSCORE=1, seed 1 then seed-2 retry, S8b LoRA, C4 prompt, DurationHead) on the soonest of the five accounts
# (sbatch --test-only), preemptible + requeue, h100|h200 -> manifest (a21_post.py train xg_v5h<f>_c<k>) -> merge per fold
# (pool_merge.py; QA stop < 60 %) -> recrop of failed originals (a32.sbatch recrop) -> pool check gate (a32.sbatch poolcheck).
# Trainings (BigPurple, G=LV) are launched after the gate. Ids -> a32/pool/launch_log.txt.
set -uo pipefail
SV=/scratch/pa2753/synvid; A=$SV/a24; P=$SV/a32/pool; X=$P/x; L=$P/launch_log.txt; mkdir -p $SV/a32/logs $X
CACC=torch_pr_39_tandon_advanced; KD="--kill-on-invalid-dep=yes"
PRE="--comment=preemption=yes;requeue=true"; CON="--constraint=h100|h200"; RES="--gres=gpu:1 --cpus-per-task=16 --mem=160G"
LORA="--lora $A/s8/train_iphone/checkpoints/step_02000/weights.safetensors 1.0"
ACCS="torch_pr_60_general torch_pr_60_tandon_priority torch_pr_60_tandon_advanced torch_pr_39_general torch_pr_39_tandon_advanced"
est() { sbatch --test-only --account=$1 "$PRE" $CON --requeue $RES --time=10:00:00 --wrap=true 2>&1 | grep -o "start at [0-9T:-]*" | cut -c10-; }
python3 $SV/a32/code/pool/pool_items.py | tee -a $L || exit 1
merges=""
for f in 1 2; do
  mans=""
  for k in $(seq 0 11); do
    c=$(printf c%02d $k); IT=$X/items_F${f}_$c; OUTD=$X/gen_F${f}_$c
    best=""; bt=9999; for a in $ACCS; do e=$(est $a); [ -n "$e" ] && [[ "$e" < "$bt" ]] && { bt=$e; best=$a; }; done
    [ -n "$best" ] || best=torch_pr_60_general
    g=$(env A21_ITEMS=$IT A21_G=$OUTD SEED=1 NOSCORE=1 PIPE=one "A21_PROMPT_PREFIX=semg3person " "A21_AUTO_DUR=1 10" "LTX_EXTRA=$LORA" \
        sbatch --parsable --job-name=a32p_g_F${f}_$c --account=$best "$PRE" $CON --requeue --time=10:00:00 \
        --output=$SV/a32/logs/%x_%j.out --export=ALL $A/code/gate.sbatch)
    m=$(sbatch --parsable $KD --dependency=afterok:$g --job-name=a32p_man_F${f}_$c --account=$CACC --partition=cs --cpus-per-task=2 \
        --mem=8G --time=0:20:00 --output=$SV/a32/logs/%x_%j.out \
        --wrap="export PYTHONNOUSERSITE=1 A21_ITEMS=$IT; $SV/envs/usr2/bin/python $SV/a21/code/a21_post.py $OUTD train xg_v5h${f}_$c")
    echo "$(date +%F_%T) F$f $c gen $g ($best, est $bt) man $m" | tee -a $L; mans="$mans:$m"
  done
  mg=$(sbatch --parsable $KD --dependency=afterok$mans --job-name=a32p_merge_F$f --account=$CACC --partition=cs --cpus-per-task=1 \
       --mem=4G --time=0:10:00 --output=$SV/a32/logs/%x_%j.out --wrap="$SV/envs/usr2/bin/python $SV/a32/code/pool/pool_merge.py $f")
  echo "F$f merge $mg" | tee -a $L; merges="$merges:$mg"
done
cd $SV/a32/code
r=$(sbatch --parsable $KD --dependency=afterok$merges --account=$CACC --partition=cs --job-name=a32p_recrop --cpus-per-task=16 --mem=48G --time=3:00:00 a32.sbatch recrop)
q=$(sbatch --parsable $KD --dependency=afterok:$r --account=$CACC --partition=cs --job-name=a32p_check --cpus-per-task=8 --mem=64G --time=4:00:00 a32.sbatch poolcheck)
echo "$(date +%F_%T) recrop $r (afterok merges$merges) poolcheck $q (afterok $r); env prompt=C4 AUTO_DUR='1 10' LoRA=S8b step 2000" | tee -a $L
