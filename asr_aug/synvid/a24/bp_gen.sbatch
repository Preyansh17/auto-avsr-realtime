#!/bin/bash
#SBATCH --job-name=bp_gen
#SBATCH --partition=a100_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=8:00:00
#SBATCH --output=/gpfs/scratch/pa2753/synvid/logs/%x_%j.out
# BigPurple fallback (PLAN 7.13/7.14): LTX generation only, seed $SEED, into $A21_G/raw. The whisper check, retry seed,
# devcrop, judge and score run on Torch afterwards (gate.sbatch resumes from the copied raw clips). Env as gate.sbatch.
set -eo pipefail
export SYNVID_ROOT=/gpfs/scratch/pa2753/synvid PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $SYNVID_ROOT/ext/LTX-2
LTX_EXTRA="--offload cpu --max-batch-size 4 ${LTX_EXTRA:-}" $SYNVID_ROOT/envs/ltx/bin/python $SYNVID_ROOT/code/ltx_run.py --seed ${SEED:?}
ls $A21_G/raw | wc -l
