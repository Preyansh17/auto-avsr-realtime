#!/bin/bash
#SBATCH --partition=a100_short
#SBATCH --gres=gpu:1
#SBATCH --exclude=a100-4023
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=6:00:00
#SBATCH --output=/gpfs/scratch/pa2753/synvid/a31/logs/%x_%j.out
# PLAN 7.31.8f: GPU half of the Torch P5 gate (a24/code/gate.sbatch) on BigPurple: Whisper label check of the seed-1 clips,
# seed-2 retry generation (S8b LoRA, md5 a44b9aac = Torch step_02000) for failures, check again. Same order and seeds as gate.sbatch.
# Whisper-large-v3 = the Torch hf_cache snapshot, run in the BigPurple ltx env (transformers 5.14; Torch nemo_asr differs).
# The Mac relay copies check.jsonl + *_s2.mp4 back to Torch, where a CPU job runs manifest / devcrop / train (a31/p5/p5_post.sbatch).
set -eo pipefail
SV=/gpfs/scratch/pa2753/synvid
export SYNVID_ROOT=$SV PYTHONNOUSERSITE=1 HF_HOME=/gpfs/scratch/pa2753/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PIPE=one A21_PROMPT_PREFIX="semg3person "
export A21_ITEMS=${A21_ITEMS:?} A21_G=${A21_G:?} FFMPEG=$SV/envs/ltx/lib/python3.12/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2
PY=$SV/envs/ltx/bin/python; rm -f $A21_G/BP_CHECK_DONE
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
check() { $PY $SV/a31/code/a21_check_bp.py $A21_G; }
gen() { (cd $SV/ext/LTX-2 && LTX_EXTRA="--offload cpu --max-batch-size 4 --lora $SV/lora/s8b_s2000.safetensors 1.0" $PY $SV/code/ltx_run.py "$@"); }
check
gen --seed 2 --retry
check
echo "raw $(ls $A21_G/raw | wc -l) s2 $(ls $A21_G/raw | grep -c _s2.mp4 || true)"; touch $A21_G/BP_CHECK_DONE; echo "done $(date)"
