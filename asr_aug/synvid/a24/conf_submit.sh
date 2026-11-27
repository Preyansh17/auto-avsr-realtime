#!/bin/bash
# A24 7.12: submit conf40 real reference, then zero-shot and C4 at seeds 1/3/5. Run on the Torch login node.
set -euo pipefail
SV=/scratch/pa2753/synvid; A=$SV/a24; I=$A/conf/gate; ACC=${ACC:-torch_pr_39_general}; PART=${PART:-l40s_public,h200_public}
ck=$A/s8/train_iphone/checkpoints/step_02000/weights.safetensors
R=$(sbatch --parsable --account=$ACC --partition=$PART $A/code/conf_real.sbatch); echo "a24_conf_real $R $ACC $(date +%F)" | tee -a $A/jobs.txt  # gates do not wait for it: conf_collect.py reads its judge file
for s in 1 3 5; do
  for cfg in zs c4; do
    G=$A/conf/${cfg}_s$s; mkdir -p $G/g5
    ln -sfn $A/conf/g4/real_a $G/g5/real_a; ln -sfn $SV/t2m2/g4/apnet.pth $G/g5/apnet.pth
    if [ $cfg = zs ]; then
      j=$(env A21_ITEMS=$I A21_G=$G SEED=$s sbatch --parsable --job-name=a24_conf_zs_s$s \
          --account=$ACC --partition=$PART --time=5:00:00 --export=ALL $A/code/gate.sbatch)
    else
      j=$(env A21_ITEMS=$I A21_G=$G SEED=$s PIPE=one A21_PROMPT_PREFIX="semg3person " LTX_EXTRA="--lora $ck 1.0" sbatch --parsable \
          --job-name=a24_conf_c4_s$s --account=$ACC --partition=$PART --time=9:00:00 --export=ALL $A/code/gate.sbatch)
    fi
    echo "a24_conf_${cfg}_s$s $j $ACC $(date +%F) $G after $R" | tee -a $A/jobs.txt
  done
done
