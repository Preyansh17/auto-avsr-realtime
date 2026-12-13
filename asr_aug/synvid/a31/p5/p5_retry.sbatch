#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=5:00:00
# PLAN 7.31.8g: seed-2 retry + re-check for P5 chunks $CHS on Torch, after the seed-1 Whisper check ran on BigPurple (check.jsonl copied
# back, paths rewritten). Same generator call / LoRA / check script as a24/code/gate.sbatch; resumable (existing clips / check lines skipped).
# Twins share a job name on two accounts: first to start cancels the pending sibling; one that finds its sibling running exits 1.
set -uo pipefail
others=$(squeue -u pa2753 -h -n "$SLURM_JOB_NAME" -o "%i %T" | awk -v me="$SLURM_JOB_ID" '$1 != me')
if echo "$others" | grep -q RUNNING; then echo "sibling already running: $others"; exit 1; fi
for j in $(echo "$others" | awk '{print $1}'); do scancel "$j" && echo "cancelled pending sibling $j"; done
set -e
SV=/scratch/pa2753/synvid; A=$SV/a24; C=$SV/a21/code; P=$SV/a31/p5
export C_INCLUDE_PATH=$SV/envs/uvpython/cpython-3.12.15-linux-x86_64-gnu/include/python3.12${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}
export PYTHONNOUSERSITE=1 HF_HOME=/scratch/pa2753/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PIPE=one A21_PROMPT_PREFIX="semg3person "
LTXL="--offload cpu --max-batch-size 4 --lora $A/s8/train_iphone/checkpoints/step_02000/weights.safetensors 1.0"
for c in ${CHS:?}; do
  export A21_ITEMS=$P/items_${c}_v7 A21_G=$P/gen_$c
  (cd $SV/ext/LTX-2 && LTX_EXTRA="$LTXL" $SV/envs/ltx/bin/python $A/code/ltx_run.py --seed 2 --retry)
  /scratch/pa2753/envs/nemo_asr/bin/python $C/a21_check.py $A21_G
  touch $A21_G/RETRY_DONE; echo "$c retry+check done $(date)"
done
