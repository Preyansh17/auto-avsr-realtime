#!/bin/bash
#SBATCH --partition=a100_short
#SBATCH --gres=gpu:1
#SBATCH --exclude=a100-4023
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=14:00:00
#SBATCH --output=/gpfs/scratch/pa2753/synvid/a31/logs/%x_%j.out
# PLAN 7.31.8 P5 BigPurple: LTX seed-1 generation for one chunk (A21_ITEMS -> A21_G/raw). = c2x bp_gen_x.sbatch with the S8b LoRA
# (lora/s8b_s2000.safetensors, md5 a44b9aac = Torch a24/s8/train_iphone step_02000). Raw clips are relayed to Torch a31/p5/gen_c<k>/raw;
# the Torch gate job skips existing seed-1 clips and does check / retry / devcrop / judge. One LTX run per GPU (22B + offload fills 80 GB).
set -eo pipefail
export SYNVID_ROOT=/gpfs/scratch/pa2753/synvid PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 PIPE=one A21_PROMPT_PREFIX="semg3person "
export A21_ITEMS=${A21_ITEMS:?} A21_G=${A21_G:?}; mkdir -p $A21_G/raw $A21_G/logs; cp $A21_ITEMS/prep.json $A21_G/ 2>/dev/null || true
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $SYNVID_ROOT/ext/LTX-2
LTX_EXTRA="--offload cpu --max-batch-size 4 --lora $SYNVID_ROOT/lora/s8b_s2000.safetensors 1.0" \
  $SYNVID_ROOT/envs/ltx/bin/python $SYNVID_ROOT/code/ltx_run.py --seed 1
n=$(ls $A21_G/raw | grep -c "_s1.mp4" || true); echo "raw s1 $n"; touch $A21_G/BP_DONE; echo "done $(date)"
