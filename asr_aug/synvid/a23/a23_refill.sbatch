#!/bin/bash
#SBATCH --job-name=a23_refill
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/pa2753/synvid/a23/logs/%x_%j.out
# PLAN 7.23 T3r: fill out-of-frame pixels of the in-home decode crops (a23_refill.py). CPU only, counts only.
set -eo pipefail
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
/scratch/pa2753/synvid/envs/usr2/bin/python /scratch/pa2753/synvid/a23/code/a23_refill.py
