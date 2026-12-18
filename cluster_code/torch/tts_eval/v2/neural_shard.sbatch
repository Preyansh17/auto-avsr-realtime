#!/bin/bash
#SBATCH --job-name=v2_neural
#SBATCH --account=torch_pr_39_general
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/pa2753/tts_eval/logs/%x_%A_%a.out
#SBATCH --error=/scratch/pa2753/tts_eval/logs/%x_%A_%a.out
set -euo pipefail
source /scratch/pa2753/tts_eval/v2/run_env.sh
echo "run=$NAME shard=$SLURM_ARRAY_TASK_ID/$NSHARDS host=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PY" neural_metrics_v2.py "${ARGS[@]}" --out-dir "$OUT" \
    --shard "$SLURM_ARRAY_TASK_ID" --num-shards "$NSHARDS"
