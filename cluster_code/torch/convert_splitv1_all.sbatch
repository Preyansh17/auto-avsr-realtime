#!/bin/bash
#SBATCH --job-name=convert_splitv1_all
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64GB
#SBATCH --gres=gpu:1
#SBATCH --partition=l40s_public
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/pa2753/auto-avsr/output/%x_%j.out
#SBATCH --account=torch_pr_39_general
set -euo pipefail
export TMPDIR=/scratch/pa2753/.tmp
export HF_HOME=/scratch/pa2753/hf_cache
export PYTHONNOUSERSITE=1
/scratch/pa2753/envs/simulstream/bin/python /scratch/pa2753/convert_splitv1_all.py
echo "Finished at $(date)"
