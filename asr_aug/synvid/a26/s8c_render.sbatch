#!/bin/bash
#SBATCH --job-name=a26_s8c_render
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/pa2753/synvid/a26/logs/%x_%j.out
# PLAN 7.26 G1: re-cut the 359 S8b iPhone clips with the corrected mouth rule (16 shards), then dataset + leak check. CPU only.
set -eo pipefail
SV=/scratch/pa2753/synvid; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
for i in $(seq 0 15); do $SV/envs/usr2/bin/python $SV/a26/code/s8c_data.py render $i 16 & done; wait
$SV/envs/usr2/bin/python $SV/a26/code/s8c_data.py dataset
