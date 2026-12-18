#!/bin/bash
#SBATCH --partition=a100_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=14:00:00
#SBATCH --output=/gpfs/scratch/pa2753/synvid/a27/logs/%x_%j.out
# PLAN 7.27 C2 BigPurple fallback: LTX seed-1 generation only for one chunk (A21_ITEMS -> A21_G/raw), same knobs as the Torch
# gate jobs (PIPE=one, prefix "semg3person ", iPhone LoRA step 2000 at 1.0, --offload cpu --max-batch-size 4). Raw clips are copied
# back to Torch a27/x/gen_F<f>_c<k>/raw; the queued Torch gate job skips existing seed-1 clips and does check / retry / devcrop / judge.
set -eo pipefail
export SYNVID_ROOT=/gpfs/scratch/pa2753/synvid PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 PIPE=one A21_PROMPT_PREFIX="semg3person "
export A21_ITEMS=${A21_ITEMS:?} A21_G=${A21_G:?}; mkdir -p $A21_G/raw $A21_G/logs; cp $A21_ITEMS/prep.json $A21_G/ 2>/dev/null || true
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $SYNVID_ROOT/ext/LTX-2
LTX_EXTRA="--offload cpu --max-batch-size 4 --lora $SYNVID_ROOT/a24/s8/train_iphone/checkpoints/step_02000/weights.safetensors 1.0" \
  $SYNVID_ROOT/envs/ltx/bin/python $SYNVID_ROOT/code/ltx_run.py --seed 1
n=$(ls $A21_G/raw | grep -c "_s1.mp4" || true); echo "raw s1 $n"; touch $A21_G/BP_DONE; echo "done $(date)"
