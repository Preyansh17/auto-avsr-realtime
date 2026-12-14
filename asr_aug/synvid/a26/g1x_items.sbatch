#!/bin/bash
#SBATCH --job-name=a26_g1x_items
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0:30:00
#SBATCH --output=/scratch/pa2753/synvid/a26/logs/%x_%j.out
# PLAN 7.26a G1 2x2: x-fixed B70 first frames (g1x_items.py). CPU only.
set -eo pipefail
SV=/scratch/pa2753/synvid; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
$SV/envs/latentsync/bin/python $SV/a26/code/g1x_items.py
