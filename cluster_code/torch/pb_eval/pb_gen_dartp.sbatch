#!/bin/bash
#SBATCH --job-name=pb_gen_dartp
#SBATCH --account=torch_pr_39_general
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/pa2753/pb_eval/logs/%x_%j.out
#SBATCH --error=/scratch/pa2753/pb_eval/logs/%x_%j.out
set -euo pipefail
export HF_HUB_OFFLINE=1
source /scratch/pa2753/pb_eval/pb_env.sh
cd /scratch/pa2753/pb_eval
"$PB_PY" pb_score_items.py --dartp --items patient_gen_items.csv --out-dir out/patient_gen
echo DONE
