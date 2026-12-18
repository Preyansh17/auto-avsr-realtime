#!/bin/bash
#SBATCH --job-name=higgs_gen
#SBATCH --account=torch_pr_39_general
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/pa2753/higgs_gen/logs/%x_%A_%a.out
#SBATCH --error=/scratch/pa2753/higgs_gen/logs/%x_%A_%a.out
set -euo pipefail
# transformers 5.12.1 (Higgs v2 support) layered over the nemo_asr torch; see higgs_gen/README.
export PYTHONPATH=/scratch/pa2753/higgs_site
export HF_HOME=/scratch/pa2753/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
PLAN=${PLAN:-/scratch/pa2753/gen_runs/plan.json}
TASK=${SLURM_ARRAY_TASK_ID:-0}
echo "host=$(hostname) plan=$PLAN task=$TASK/$NTASKS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd /scratch/pa2753/higgs_gen
/scratch/pa2753/envs/nemo_asr/bin/python gen_higgs.py --plan "$PLAN" --task "$TASK" --num-tasks "$NTASKS" ${EXTRA:-}
