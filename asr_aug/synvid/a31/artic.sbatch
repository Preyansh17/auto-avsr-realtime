#!/bin/bash
#SBATCH --job-name=a31_artic
#SBATCH --account=torch_pr_39_tandon_advanced
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/pa2753/synvid/a31/logs/%x_%j.out
# PLAN 7.31.2: real vs C4 vs V7 articulation on B70 (artic.py measure, usr2 env) then 8 side-by-side mp4s (render, devcrop env).
set -eo pipefail
SV=/scratch/pa2753/synvid; X=$SV/a31/code; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
$SV/envs/usr2/bin/python $X/artic.py measure
$SV/envs/devcrop/bin/python $X/artic.py render
echo "a31 artic done $(date)"
