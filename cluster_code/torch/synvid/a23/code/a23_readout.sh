#!/bin/bash
# Torch side: fp32 chain readout. usage: a23_readout.sh TAG arm1 [arm2 ...]  (arms = run dir names under a23/runs; baseline = runs/stock)
set -euo pipefail
SV=/scratch/pa2753/synvid; X=$SV/a23/runs; cd $SV/a23; TAG=$1; shift
P=""; for r in a20_home a19_s3_oov a19_s3_test a19_s3ov_test a21_v34_test t_val65; do P="$P stock=$X/stock/evaluation/$r.predictions.json"; done
for arm in "$@"; do for f in $X/$arm/evaluation/*.predictions.json; do P="$P $arm=$f"; done; done
j=$(sbatch --parsable --account=torch_pr_39_general "--comment=preemption=yes;requeue=true" --constraint="a100|h100|h200" \
    --export=ALL,TAG=$TAG,DTYPE=fp32,PREDS="${P# }" code/a23_chain.sbatch < /dev/null)
echo "a23_chain $TAG $j $(date +%F_%T) arms $*" | tee -a jobs.txt
