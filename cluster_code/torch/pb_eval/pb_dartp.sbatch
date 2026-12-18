#!/bin/bash
#SBATCH --job-name=pb_dartp
#SBATCH --account=torch_pr_39_general
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/pa2753/pb_eval/logs/%x_%j.out
#SBATCH --error=/scratch/pa2753/pb_eval/logs/%x_%j.out
set -euo pipefail
# Compute nodes have no internet; the wav2vec2 espeak checkpoint is already in HF_HOME.
export HF_HUB_OFFLINE=1
source /scratch/pa2753/pb_eval/pb_env.sh
cd /scratch/pa2753/pb_eval
LIMIT_ARG=""
[ -n "${LIMIT:-}" ] && LIMIT_ARG="--limit $LIMIT"
"$PB_PY" pb_score.py --dartp --pairs /scratch/pa2753/tts_eval/pairs_patient_base.json \
    --out-dir "${OUT:-out/patient_base}" $LIMIT_ARG
echo DONE
