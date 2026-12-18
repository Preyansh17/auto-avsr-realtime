#!/bin/bash
#SBATCH -J f1b_xychk
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 1:00:00
#SBATCH -o /scratch/pa2753/f1/logs/f1b_xychk_%j.out
R=/scratch/pa2753/f1
cd $R/repo
for S in audio_sp1 audio_xy audio_speed; do
  for RT in 0 1; do
    echo "=== path_audio holdout speed=$S RATE=$RT"
    env -u MAXDEV -u WE -u SAVE -u ROWS_OUT RATE=$RT FSFE=1 WF=0.5 W=0.7 OMP_NUM_THREADS=8 $R/env/bin/python -u -I analysis/path_audio.py holdout $R/data $R/bundle/v3_bundle/a1_v3_refine2/holdout.parquet $R/preds/$S/test_speed.npz 2>&1 | grep -v "^\s*$" | tail -4
  done
  echo "=== rate_shape speed=$S"
  SPEED=$R/preds/$S/test_speed.npz $R/env/bin/python -u -I $R/work/xy_check/rate_shape_sp.py 2>&1 | grep -E "ends=" 
done
