#!/bin/bash
# PLAN 7.22 B: resubmit the Torch gate for a conf40 run whose raw clips were generated on BigPurple and pulled into
# a24/conf/<cfg>_s<seed> (a24/bp_move.sh pull). gate.sbatch skips items whose raw clip exists, so this runs the whisper
# check, devcrop, stock judge and score only. Settings = the original 7.22 B submits (24717481-87).
# usage (Torch login node): conf_resume.sh k1a|v4 SEED
set -euo pipefail
cfg=$1; s=$2; SV=/scratch/pa2753/synvid; A=$SV/a24; G=$A/conf/${cfg}_s$s
ck=$A/s8/train_iphone/checkpoints/step_02000/weights.safetensors
n=$(ls $G/raw/*_s$s.mp4 | wc -l); echo "raw clips $n"
export A21_ITEMS=$A/conf/gate A21_G=$G SEED=$s PIPE=one
case $cfg in
  k1a) ;;
  v4) export A21_PROMPT_PREFIX="semg3person " LTX_EXTRA="--lora $ck 1.0 --video-cfg-guidance-scale 4.0";;
  *) echo "bad cfg $cfg"; exit 2;;
esac
j=$(sbatch --parsable --job-name=a22_conf_${cfg}_s${s}_r --account=torch_pr_39_general "--comment=preemption=yes;requeue=true" \
    --constraint="a100|h100|h200" --time=4:00:00 --export=ALL $A/code/gate.sbatch < /dev/null)
echo "a22_conf_${cfg}_s${s}_r $j torch_pr_39_general $(date +%F) $G (BigPurple raw pulled, $n clips; PLAN 7.22 B)" | tee -a $A/jobs.txt
