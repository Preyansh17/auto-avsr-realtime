#!/bin/bash
#SBATCH -J f1b_atest
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 0:40:00
#SBATCH -o /scratch/pa2753/f1/logs/f1b_atest_%j.out
cd /scratch/pa2753/f1/repo
REUSE=1 REL=0.02 SB=3 PATH_ANCHOR=0 OVERLAP=/scratch/pa2753/f1/preds/end_stack/overlap_detect.csv /scratch/pa2753/f1/env/bin/python -u -I src/anchor_seen.py /scratch/pa2753/f1/data /scratch/pa2753/f1/work/thumbs_u8 /scratch/pa2753/f1/preds/sub/sub_v4l_seam.csv /scratch/pa2753/f1/preds/audio_adapt/test_speed.npz /scratch/pa2753/f1/work/anchor_v4l test
