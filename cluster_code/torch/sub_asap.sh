#!/bin/bash
# Resubmit pending X9 keeper + ViT-g seeds 6-11 jobs under tandon_priority on a100_tandon,h100_tandon
# (test-only 21:48 today vs 09:40 tomorrow on tandon_advanced). New jobs first, then cancel old pending ones.
cd $SCRATCH/penalty_kick
K=$SCRATCH/pk_x13f/hpc/x9_keeper_g384_fold.sbatch
V=$SCRATCH/pk_x13f/hpc/vjepa_g384_fold.sbatch
G="--parsable --account=torch_pr_60_tandon_priority --partition=a100_tandon,h100_tandon --export=ALL"
C="--parsable --account=torch_pr_60_general --partition=cpu_short --gres=none --mem=16G --time=00:30:00 --export=ALL"
SEED=2 FOLD=0 RESUME=1 sbatch --test-only $G $K 2>&1 | tail -1
new=""
# X9 keeper: seed 0 folds done -> assemble only; seed 1 folds 0-1 done; seed 2 all folds
a0=$(SEED=0 RESUME=1 sbatch $G --time=03:00:00 $K); new="$new $a0"; as=":$a0"
for s in 1 2; do
  [ $s = 1 ] && F="2 3 4" || F="0 1 2 3 4"
  ids=""
  for f in $F; do j=$(SEED=$s FOLD=$f RESUME=1 sbatch $G $K); ids="$ids:$j"; new="$new $j"; done
  a=$(SEED=$s RESUME=1 sbatch $G --time=03:00:00 --dependency=afterok$ids $K); as="$as:$a"; new="$new $a"
  echo "x9 seed $s folds$ids assemble $a"
done
v=$(AVG=1 sbatch $C --dependency=afterok$as $K); new="$new $v"
echo "x9 seed 0 assemble $a0 avg $v"
# ViT-g seeds 6-11 (nice 100 so X9 keeper goes first among my jobs)
as=""
for s in 6 7 8 9 10 11; do
  ids=""
  for f in 0 1 2 3 4; do j=$(SEED=$s FOLD=$f RESUME=1 sbatch $G --nice=100 $V); ids="$ids:$j"; new="$new $j"; done
  a=$(SEED=$s RESUME=1 sbatch $G --nice=100 --time=03:00:00 --dependency=afterok$ids $V); as="$as:$a"; new="$new $a"
  echo "vjg seed $s folds$ids assemble $a"
done
v=$(AVG=1 sbatch $C --dependency=afterok$as $V); new="$new $v"
echo "vjg avg $v"
n=$(echo $new | wc -w); echo "submitted $n"
[ "$n" -eq 49 ] || { echo "count mismatch, not cancelling old"; exit 1; }
scancel 21146955 21146958 21146962 21146963 21146964 21146965 21146970 21146972 21146973 21146974 21146975 21146976 \
  $(squeue -u pa2753 -h -n pk_vjg384f -o %i | grep -vwE "$(echo $new | tr ' ' '|')") && echo cancelled old
squeue -u pa2753 -h -o "%j %a %T" | sort | uniq -c
