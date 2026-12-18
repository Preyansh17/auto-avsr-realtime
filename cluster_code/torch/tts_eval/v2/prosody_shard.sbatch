#!/bin/bash
#SBATCH --job-name=v2_prosody
#SBATCH --account=torch_pr_39_general
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/pa2753/tts_eval/logs/%x_%A_%a.out
#SBATCH --error=/scratch/pa2753/tts_eval/logs/%x_%A_%a.out
set -euo pipefail
source /scratch/pa2753/tts_eval/v2/run_env.sh
echo "run=$NAME shard=$SLURM_ARRAY_TASK_ID/$NSHARDS host=$(hostname)"
"$PY" prosody_metrics_v2.py "${ARGS[@]}" --out-dir "$OUT" \
    --shard "$SLURM_ARRAY_TASK_ID" --num-shards "$NSHARDS" --workers "$SLURM_CPUS_PER_TASK"
