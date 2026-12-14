#!/bin/bash
#SBATCH --job-name=a27_prep
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/pa2753/synvid/a27/logs/%x_%j.out
# PLAN 7.27 C2 CPU prep: R-rule first frames per fold (c2_frames.py) -> MediaPipe QA + stop rule (c2_qa.py) -> gate items
# (c2_items.py). Exit non-zero on any failure or the QA stop, so the generation jobs (afterok) never start. Env: none.
set -eo pipefail
SV=/scratch/pa2753/synvid; X=$SV/a27/code; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
$SV/envs/latentsync/bin/python $X/c2_frames.py
$SV/envs/devcrop/bin/python $X/c2_qa.py
$SV/envs/usr2/bin/python $X/c2_items.py
echo "a27 prep done $(date)"
