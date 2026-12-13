#!/bin/bash
#SBATCH --job-name=a31_c2x_prep
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/pa2753/synvid/a31/logs/%x_%j.out
# PLAN 7.31.6 C2X CPU prep (= a27 c2_prep.sbatch, a31 scripts): R-rule first frames, mouth x at TXF, per fold (c2x_frames.py) -> MediaPipe QA + stop rule (c2x_qa.py) -> gate items
# (c2x_items.py). Exit non-zero on any failure or the QA stop, so the generation jobs (afterok) never start. Env: none.
set -eo pipefail
SV=/scratch/pa2753/synvid; X=$SV/a31/code; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
$SV/envs/latentsync/bin/python $X/c2x_frames.py
$SV/envs/devcrop/bin/python $X/c2x_qa.py
$SV/envs/usr2/bin/python $X/c2x_items.py
echo "a31 c2x prep done $(date)"
