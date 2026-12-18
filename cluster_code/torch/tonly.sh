cd $SCRATCH/penalty_kick
X=$SCRATCH/pk_x13/hpc/x13_twostream.sbatch
P=$(sinfo -h -o "%P" | sort -u | grep -E "^(a100|h100|h200|l40s)" )
for p in $P; do for a in torch_pr_60_tandon_priority torch_pr_60_tandon_advanced torch_pr_60_general torch_pr_39_tandon_advanced torch_pr_39_general; do
 r=$(SEEDS=1 timeout 20 sbatch --test-only --account=$a --partition=$p $X 2>&1 | tail -1)
 case "$r" in *"to start at"*) echo "$p $a ${r#*start at }" | cut -c1-90;; esac
done; done
