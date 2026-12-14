#!/bin/bash
#SBATCH --job-name=a32_s8d_render
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --output=/scratch/pa2753/synvid/a32/logs/%x_%j.out
# PLAN 8.4.3 S8d: re-cut the 359 S8b iPhone clips with the tail-keeping window (16 shards), then dataset + leak check. CPU only.
set -eo pipefail; mkdir -p /scratch/pa2753/synvid/a32/d/s8d/clips
SV=/scratch/pa2753/synvid; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
for i in $(seq 0 15); do $SV/envs/usr2/bin/python $SV/a32/code/d/s8d_data.py render $i 16 & done; wait
$SV/envs/usr2/bin/python $SV/a32/code/d/s8d_data.py dataset
