#!/bin/bash
#SBATCH --job-name=a31_hand
#SBATCH --account=torch_pr_39_tandon_advanced
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/pa2753/synvid/a31/logs/%x_%j.out
# PLAN 7.31.3 H0: recording-condition stats per source (handheld.py, usr2 env).
set -eo pipefail
SV=/scratch/pa2753/synvid; X=$SV/a31/code; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
$SV/envs/usr2/bin/python $X/handheld.py
echo "a31 handheld done $(date)"
