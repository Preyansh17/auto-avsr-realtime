#!/bin/bash
#SBATCH -J f1b_xychk2
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 1:00:00
#SBATCH -o /scratch/pa2753/f1/logs/f1b_xychk2_%j.out
R=/scratch/pa2753/f1
for S in audio_xy audio_sp1 audio_speed; do
  echo "=== rate_shape XYG=1 (g and oracle from xy displacement) speed=$S"
  XYG=1 SPEED=$R/preds/$S/test_speed.npz $R/env/bin/python -u -I $R/work/xy_check/rate_shape_sp.py 2>&1 | grep -E "ends=|Error|error"
done
