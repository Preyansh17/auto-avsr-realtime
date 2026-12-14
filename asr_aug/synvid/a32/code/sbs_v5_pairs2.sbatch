#!/bin/bash
#SBATCH --job-name=a32_sbs_v5p2
#SBATCH --account=torch_pr_39_tandon_advanced
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0:30:00
#SBATCH --output=/scratch/pa2753/synvid/a32/sbs_v5p2_%j.out
set -eo pipefail
SV=/scratch/pa2753/synvid; export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
$SV/envs/devcrop/bin/python $SV/a32/code/sbs_v5_pairs2.py
