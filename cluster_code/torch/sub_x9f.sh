cd $SCRATCH/penalty_kick
S=$SCRATCH/pk_x13f/hpc/x9_keeper_g384_fold.sbatch
A="--parsable --account=torch_pr_60_tandon_advanced --partition=a100_tandon --export=ALL"
SEED=0 FOLD=0 sbatch --test-only $A $S 2>&1 | tail -1
ls features/vft_crops_keeper.npy || exit 1
as=""
for s in 0 1 2; do
  ids=""
  for f in 0 1 2 3 4; do j=$(SEED=$s FOLD=$f RESUME=1 sbatch $A $S); ids="$ids:$j"; done
  a=$(SEED=$s RESUME=1 sbatch $A --time=03:00:00 --dependency=afterok$ids $S); as="$as:$a"
  echo "seed $s folds${ids} assemble $a"
done
v=$(AVG=1 sbatch --parsable --account=torch_pr_60_general --partition=cpu_short --gres=none --mem=16G --time=00:30:00 --export=ALL --dependency=afterok$as $S)
echo "avg $v"
scancel 20956726 20956727 && echo cancelled old twins
