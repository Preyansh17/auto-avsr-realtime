#!/bin/bash
#SBATCH --job-name=pb_exp1gt
#SBATCH --account=torch_pr_39_general
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/pa2753/pb_eval/logs/%x_%j.out
#SBATCH --error=/scratch/pa2753/pb_eval/logs/%x_%j.out
set -euo pipefail
export HF_HUB_OFFLINE=1
source /scratch/pa2753/pb_eval/pb_env.sh
cd /scratch/pa2753/pb_eval
"$PB_PY" pb_score_items.py --dartp --items exp1gt_items.csv --out-dir out/exp1gt
echo DONE
