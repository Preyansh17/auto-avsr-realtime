#!/bin/bash
#SBATCH -J f1l_sweep
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 1:30:00
#SBATCH -o /scratch/pa2753/f1/logs/f1l_sweep_%j.out
cd /scratch/pa2753/f1
env/bin/python -u -I repo/analysis/lag_sel.py data bundle preds/speed_ft preds/lag_sel
