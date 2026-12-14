#!/bin/bash
#SBATCH --partition=a100_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=4:00:00
#SBATCH --nice=100
#SBATCH --output=/gpfs/scratch/pa2753/synvid/a32/logs/%x_%j.out
# PLAN 8.3.9 LV-400 BigPurple hedge: LTX seed-1 generation for one sub-chunk (30 items) of a pool chunk (A21_ITEMS -> A21_G/raw).
# Same call as Torch a24/code/gate.sbatch gen(): ltx_run.py (md5 f24ae16f on both), --offload cpu --max-batch-size 4, PIPE=one,
# prefix "semg3person ", A21_AUTO_DUR="1 10" (DurationHead), S8b LoRA lora/s8b_s2000.safetensors (md5 a44b9aac = Torch a24/s8 step 2000).
# First frames remapped to the BigPurple copies (191 files, md5-equal). Raw clips are relayed to Torch a32/pool/x/gen_F<f>_c<k>/raw by
# a32/pool/bp_pool_relay.sh (never overwriting); the Torch gate job skips existing seed-1 clips and does check / retry / devcrop.
# --nice so the LS-400 trainings go first. One LTX run per GPU.
set -eo pipefail
export SYNVID_ROOT=/gpfs/scratch/pa2753/synvid PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 PIPE=one A21_PROMPT_PREFIX="semg3person " A21_AUTO_DUR="1 10"
export A21_ITEMS=${A21_ITEMS:?} A21_G=${A21_G:?}; mkdir -p $A21_G/raw $A21_G/logs; cp $A21_ITEMS/prep.json $A21_G/ 2>/dev/null || true
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $SYNVID_ROOT/ext/LTX-2
LTX_EXTRA="--offload cpu --max-batch-size 4 --lora $SYNVID_ROOT/lora/s8b_s2000.safetensors 1.0" \
  $SYNVID_ROOT/envs/ltx/bin/python $SYNVID_ROOT/code/ltx_run.py --seed 1
n=$(ls $A21_G/raw | grep -c "_s1.mp4" || true); echo "raw s1 in chunk dir $n"; touch $A21_ITEMS/BP_DONE; echo "done $(date)"
