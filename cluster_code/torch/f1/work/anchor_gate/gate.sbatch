#!/bin/bash
#SBATCH -J f1b_agate
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 1:00:00
#SBATCH -o /scratch/pa2753/f1/logs/f1b_agate_%j.out
cd /scratch/pa2753/f1/repo
REUSE=1 /scratch/pa2753/f1/env/bin/python -u -I src/anchor_seen.py /scratch/pa2753/f1/data /scratch/pa2753/f1/work/thumbs_u8 /scratch/pa2753/f1/preds/end_stack/oof_rows_v4r.csv /scratch/pa2753/f1/preds/audio_speed/speed_folds.npz /scratch/pa2753/f1/work/anchor_gate val
