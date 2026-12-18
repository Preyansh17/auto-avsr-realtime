#!/bin/bash
#SBATCH --job-name=score_exp1
#SBATCH --account=torch_pr_39_general
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/pa2753/higgs_gen/logs/%x_%j.out
#SBATCH --error=/scratch/pa2753/higgs_gen/logs/%x_%j.out
set -euo pipefail
export HF_HOME=/scratch/pa2753/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd /scratch/pa2753/higgs_gen
/scratch/pa2753/envs/nemo_asr/bin/python score_exp1.py
