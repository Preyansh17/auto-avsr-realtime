#!/bin/bash
# Merge the shards of one run. KIND=prosody|neural. Runs only if every shard task succeeded
# (submitted with --dependency=afterok on the shard array).
#SBATCH --job-name=v2_merge
#SBATCH --account=torch_pr_39_general
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/pa2753/tts_eval/logs/%x_%j.out
#SBATCH --error=/scratch/pa2753/tts_eval/logs/%x_%j.out
set -euo pipefail
source /scratch/pa2753/tts_eval/v2/run_env.sh
echo "merge $KIND run=$NAME"
case "$KIND" in
  prosody) "$PY" prosody_metrics_v2.py "${ARGS[@]}" --out-dir "$OUT" --merge --num-shards "$NSHARDS" ;;
  neural)  "$PY" neural_metrics_v2.py  "${ARGS[@]}" --out-dir "$OUT" --merge --num-shards "$NSHARDS" ;;
  *) echo "unknown KIND=$KIND" >&2; exit 2 ;;
esac
