#!/bin/bash
# PLAN 8.2 V5 test launcher (Torch login node, sbatch only). 14 generation jobs through a24/code/gate.sbatch (NOSCORE=1):
#   A  v5c_s{1,3,5}: V5 = C4 + DurationHead on conf40 (a24/conf/gate)
#   B  k3c_s{1,3,5}: K3 = zero-shot (pipe two) + DurationHead on conf40
#   C  v5h_c{0..3}, c4h_c{0..3}: 240 C2 items with the C4 prompt (a32/v5_items.py), seed 1, with / without DurationHead
# Ids -> a32/gen/launch_log.txt.
set -euo pipefail
SV=/scratch/pa2753/synvid; A=$SV/a24; O=$SV/a32/gen; L=$O/launch_log.txt; mkdir -p $O $SV/a32/logs
ACC=${ACC:-torch_pr_39_tandon_advanced}
PRE="--comment=preemption=yes;requeue=true"; CON="--constraint=a100|h100|h200"
LORA="--lora $A/s8/train_iphone/checkpoints/step_02000/weights.safetensors 1.0"
python3 $SV/a32/code/v5_items.py | tee -a $L
sub() {  # name items time env...
  local n=$1 it=$2 t=$3; shift 3
  local j; j=$(env A21_ITEMS=$it A21_G=$O/$n NOSCORE=1 "$@" sbatch --parsable --job-name=a32_$n --account=$ACC "$PRE" $CON --requeue \
     --time=$t --output=$SV/a32/logs/%x_%j.out --export=ALL $A/code/gate.sbatch)
  echo "$(date +%F_%T) a32_$n $j $ACC A21_ITEMS=$it $*" | cut -c1-400 | tee -a $L
}
for s in 1 3 5; do
  sub v5c_s$s $A/conf/gate 6:00:00 SEED=$s PIPE=one "A21_PROMPT_PREFIX=semg3person " "A21_AUTO_DUR=1 10" "LTX_EXTRA=$LORA"
  sub k3c_s$s $A/conf/gate 6:00:00 SEED=$s "A21_AUTO_DUR=1 10"
done
for j in 0 1 2 3; do
  sub v5h_c$j $O/items_home_c$j 8:00:00 SEED=1 PIPE=one "A21_PROMPT_PREFIX=semg3person " "A21_AUTO_DUR=1 10" "LTX_EXTRA=$LORA"
  sub c4h_c$j $O/items_home_c$j 8:00:00 SEED=1 PIPE=one "A21_PROMPT_PREFIX=semg3person " "LTX_EXTRA=$LORA"
done
