#!/bin/bash
# PLAN 7.25 C1O launch: c1o.sbatch (items + outpaint + QA), then 12 C4-settings LTX runs (O and R x heldout30 / conf40 x
# seeds 1/3/5, a24/code/gate.sbatch, afterok c1o), then judge J + collector (b22_judge.sbatch, B22_OUT=b22_c1o.json,
# afterany all 12). Usage: ACCT=<slurm account> bash c1o_submit.sh. Job ids -> a22/jobs.txt.
set -euo pipefail
SV=/scratch/pa2753/synvid; ACCT=${ACCT:?}; J=$SV/a22/jobs.txt
PRE=(--account=$ACCT --comment="preemption=yes;requeue=true" --constraint="a100|h100|h200")
LORA=$SV/a24/s8/train_iphone/checkpoints/step_02000/weights.safetensors; [ -f $LORA ]
SN=$(ls -d /scratch/pa2753/hf_cache/hub/models--diffusers--stable-diffusion-xl-1.0-inpainting-0.1/snapshots/*/ | head -1)
for f in model_index.json unet/diffusion_pytorch_model.fp16.safetensors vae/diffusion_pytorch_model.fp16.safetensors \
         text_encoder/model.fp16.safetensors text_encoder_2/model.fp16.safetensors; do [ -s $SN/$f ] || { echo "SDXL inpainting missing $f"; exit 2; }; done
[ -e $SV/a22/c1o/pylib/tqdm-4.67.3.dist-info ] || { echo "no tqdm shim"; exit 2; }
c=$(sbatch --parsable "${PRE[@]}" $SV/a22/code/c1o.sbatch)
echo "a22_c1o $c $ACCT $(date +%F) (PLAN 7.25 C1O items + outpaint + QA)" >> $J
deps=()
for arm in O R; do for st in h c; do for s in 1 3 5; do
  G=$SV/a22/c1o/${arm}_${st}_s$s
  id=$(A21_ITEMS=$SV/a22/c1o/items_${st}_$arm A21_G=$G SEED=$s PIPE=one A21_PROMPT_PREFIX="semg3person " LTX_EXTRA="--lora $LORA 1.0" \
       sbatch --parsable --job-name=a22_c1o${arm}${st}_s$s "${PRE[@]}" --time=6:00:00 --dependency=afterok:$c --kill-on-invalid-dep=yes --export=ALL $SV/a24/code/gate.sbatch)
  deps+=($id); echo "a22_c1o${arm}${st}_s$s $id $ACCT $(date +%F) $G (PLAN 7.25 C1O, C4 settings)" >> $J
done; done; done
b=$(B22_OUT=b22_c1o.json sbatch --parsable --account=$ACCT --constraint="a100|h100|h200" --comment="preemption=yes;requeue=true" \
    --dependency=afterany:$(IFS=:; echo "${deps[*]}") --export=ALL $SV/a22/code/b22_judge.sbatch)
echo "a22_bJ_c1o $b $ACCT $(date +%F) (PLAN 7.25 judge J + b22_c1o.json)" >> $J
echo "c1o $c; gens ${deps[*]}; judge $b"
