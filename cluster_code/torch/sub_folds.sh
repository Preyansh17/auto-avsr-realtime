cd $SCRATCH/penalty_kick
S=$SCRATCH/pk_x13f/hpc/x13_twostream.sbatch
A="--parsable --account=torch_pr_60_tandon_advanced --partition=a100_tandon --export=ALL"
for s in 1 2; do
  ids=""
  for f in 0 1 2 3 4; do
    j=$(SNAP=pk_x13f SEEDS=$s FOLD=$f RESUME=1 sbatch $A --time=04:00:00 $S); ids="$ids:$j"
  done
  a=$(SNAP=pk_x13f SEEDS=$s RESUME=1 sbatch $A --time=03:00:00 --dependency=afterok$ids $S)
  echo "seed $s folds${ids} assemble $a"
done
ids=""
for f in 3 4; do
  j=$(SNAP=pk_x13f SEEDS=0 FOLD=$f RESUME=1 sbatch $A --time=04:00:00 --dependency=afterany:21050210 $S); ids="$ids:$j"
done
a=$(SNAP=pk_x13f SEEDS=0 RESUME=1 sbatch $A --time=03:00:00 --dependency=afterok$ids $S)
echo "seed 0 folds${ids} assemble $a"
scancel 21105725 21105726 21105727 21105728 21050211 && echo cancelled old
