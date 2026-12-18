#!/bin/bash
#SBATCH -J f1a_flow
#SBATCH -c 16
#SBATCH --mem 48G
#SBATCH -t 2:00:00
#SBATCH --array 0-11
#SBATCH -o /scratch/pa2753/f1/logs/f1a_flow_%A_%a.out
cd /scratch/pa2753/f1
OMP_NUM_THREADS=1 env/bin/python -u -I repo/src/flow_feats.py data work/flow_seen $SLURM_ARRAY_TASK_ID 12 15 work/flow_seen/clips.txt
