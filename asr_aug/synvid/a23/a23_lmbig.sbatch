#!/bin/bash
#SBATCH --job-name=a23_lmbig
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/pa2753/synvid/a23/logs/%x_%j.out
# PLAN 7.23 T5: Qwen2.5-0.5B vs gemma-4-E2B-it re-rank of the T0 soup n-best (a23_lmbig.py), ltx env (transformers 5.x).
# env PREDS (space-separated name=path), OUT.
set -eo pipefail
SV=/scratch/pa2753/synvid; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export PYTHONNOUSERSITE=1 DASR_SRC=$D/code/hpc/third_party/dasr_metrics HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nvidia-smi --query-gpu=name --format=csv,noheader
$SV/envs/ltx/bin/python $SV/a23/code/a23_lmbig.py --out ${OUT:?} --preds ${PREDS:?}
echo LMBIG DONE
