#!/bin/bash
# Resubmit ViT-g seeds 6-11 without nice (user 2026-10-28: no deprioritizing). Old jobs cancelled separately by ID.
cd $SCRATCH/penalty_kick
V=$SCRATCH/pk_x13f/hpc/vjepa_g384_fold.sbatch
G="--parsable --account=torch_pr_60_tandon_priority --partition=a100_tandon,h100_tandon --export=ALL"
C="--parsable --account=torch_pr_60_general --partition=cpu_short --gres=none --mem=16G --time=00:30:00 --export=ALL"
as=""; new=""
for s in 6 7 8 9 10 11; do
  ids=""
  for f in 0 1 2 3 4; do j=$(SEED=$s FOLD=$f RESUME=1 sbatch $G $V); ids="$ids:$j"; new="$new $j"; done
  a=$(SEED=$s RESUME=1 sbatch $G --time=03:00:00 --dependency=afterok$ids $V); as="$as:$a"; new="$new $a"
  echo "vjg seed $s folds$ids assemble $a"
done
v=$(AVG=1 sbatch $C --dependency=afterok$as $V); new="$new $v"
echo "vjg avg $v"; echo "NEW$new"; echo "submitted $(echo $new | wc -w)"
