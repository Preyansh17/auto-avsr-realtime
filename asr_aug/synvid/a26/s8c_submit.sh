#!/bin/bash
# PLAN 7.26a G1 2x2 on B70 (heldout30 + conf40, seeds 1/3/5, C4 settings, only LoRA and first frames vary):
#   s8c  = S8c LoRA (corrected-mouth-y crops) + C4 frames      c4x  = S8b LoRA + x-fixed C4 frames
#   s8cx = S8c LoRA + x-fixed C4 frames                         c4   = existing (a24/c, a24/conf)
# CPU render + leak/frame check -> S8c preprocess + train (afterok); CPU x-fixed items (g1x); 18 gates; judge J + b22
# collector into a22/b/b22_s8c.json (afterany all gates and afterany the C1O judge, so two judge jobs never write the same
# J files at once). --requeue on every preemptible job (Torch JobRequeue=0).
# Usage: ACCT=<account> C1O_JUDGE=<jobid> bash s8c_submit.sh
set -euo pipefail
SV=/scratch/pa2753/synvid; X=$SV/a26/code; ACCT=${ACCT:?}; L=$SV/a26/launch_log.txt; mkdir -p $SV/a26/logs $SV/a26/s8c $SV/a26/g1x
PRE=(--account=$ACCT --requeue --comment="preemption=yes;requeue=true" --constraint="a100|h100|h200")
S8B=$SV/a24/s8/train_iphone/checkpoints/step_02000/weights.safetensors; S8C=$SV/a26/s8c/train/checkpoints/step_02000/weights.safetensors
[ -f $S8B ] || { echo "no S8b LoRA"; exit 2; }
r=$(sbatch --parsable --account=$ACCT $X/s8c_render.sbatch); echo "a26 S8c render (CPU) $r $ACCT $(date +%F)" >> $L
t=$(sbatch --parsable "${PRE[@]}" --dependency=afterok:$r --kill-on-invalid-dep=yes $X/s8c_train.sbatch); echo "a26 S8c train $t $ACCT $(date +%F)" >> $L
x=""; [ -f $SV/a26/g1x/items_prep.json ] || { x=$(sbatch --parsable --account=$ACCT $X/g1x_items.sbatch); echo "a26 g1x items (CPU) $x $ACCT $(date +%F)" >> $L; }
for st in h c; do [ -n "$x" ] || [ "$(grep -c . $SV/a26/g1x/items_$st/items.jsonl)" -gt 0 ] || { echo "g1x items_$st empty"; exit 2; }; done
g=()
gate() {  # recipe, lora, dependency, set (h|c), items dir, out dir prefix
  local rec=$1 lora=$2 dep=$3 st=$4 items=$5 pfx=$6 s id D=()
  dep=$(echo "$dep" | tr -s ':' | sed 's/^://; s/:$//'); [ -n "$dep" ] && D=(--dependency=afterok:$dep --kill-on-invalid-dep=yes)
  for s in 1 3 5; do
    id=$(A21_ITEMS=$items A21_G=${pfx}_s$s SEED=$s PIPE=one A21_PROMPT_PREFIX="semg3person " LTX_EXTRA="--lora $lora 1.0" \
         sbatch --parsable --job-name=a26_${rec}_${st}_s$s "${PRE[@]}" --time=6:00:00 ${D[@]+"${D[@]}"} \
         --export=ALL $SV/a24/code/gate.sbatch)
    g+=($id); echo "a26 G1 $rec $st s$s $id $ACCT $(date +%F) ${pfx#$SV/}_s$s" >> $L
  done
}
gate s8c  $S8C "$t"    h $SV/a21/gate          $SV/a26/s8c/gate_h
gate s8c  $S8C "$t"    c $SV/a24/conf/gate     $SV/a26/s8c/gate_c
gate c4x  $S8B "$x"    h $SV/a26/g1x/items_h   $SV/a26/g1x/c4x_h
gate c4x  $S8B "$x"    c $SV/a26/g1x/items_c   $SV/a26/g1x/c4x_c
gate s8cx $S8C "$t:$x" h $SV/a26/g1x/items_h   $SV/a26/g1x/s8cx_h
gate s8cx $S8C "$t:$x" c $SV/a26/g1x/items_c   $SV/a26/g1x/s8cx_c
j=$(B22_OUT=b22_s8c.json sbatch --parsable "${PRE[@]}" --time=8:00:00 --dependency=afterany:$(IFS=:; echo "${g[*]}"):${C1O_JUDGE:?} \
    --export=ALL $SV/a22/code/b22_judge.sbatch); echo "a26 G1 judge J $j $ACCT $(date +%F) -> a22/b/b22_s8c.json" >> $L
echo "render $r; train $t; g1x $x; gates ${g[*]}; judge $j"
