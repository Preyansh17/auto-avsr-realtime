#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=5:00:00
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --output=/scratch/pa2753/synvid/a28/logs/%x_%j.out
# PLAN 7.28 decode of one checkpoint with Tianyu's usr2_eval.py (copied, a28/code/tianyu), a20_home only (193 in-home clips):
#   fp32/  plain fp32 decode (run_dir) + delayed Qwen2.5-0.5B fusion 0.1 (fus_lm0.1_lb0), same encoder output
#   q8/    the same with --sim-int8 --fp16 (his phone simulation; the 81 chain input is q8/fus_lm0.1_lb0)
# Flags as his tw_chainx.sbatch: --beam 10 --ctc-weight 0.1 --nbest 5 --nbest-keep 20 --qwen-fusion <HF Qwen2.5-0.5B>
# --fusion-delayed --fusion-ctx <his app45 ctx, re-keyed> --fusion-grid 0.1:0 (+ --time-decode).
# env NAME (a28/runs/$NAME) and CK (checkpoint file) or SOUP (soup dir with ingredients.txt: WiSE 0.75 rebuilt as soup.sbatch,
# kept until both decodes are done, then deleted). Restartable (usr2_eval skips roles already written).
set -eo pipefail
SV=/scratch/pa2753/synvid; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export USR2_ROOT=$D/code/third_party/usr2_e9e9c94 DASR_SRC=$D/code/hpc/third_party/dasr_metrics PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=$SV/envs/usr2/bin/python; C=$SV/v1/code; BASE=$SV/models/usr2/vsr_huge_hr.pth; SR=$SV/a25/split; T=$SV/a28/code/tianyu
NAME=${NAME:?}; R=$SV/a28/runs/$NAME; mkdir -p $R
nvidia-smi --query-gpu=name --format=csv,noheader | tee -a $R/gpu.txt; echo "$NAME CK=${CK:-} SOUP=${SOUP:-} job=$SLURM_JOB_ID $(date)" >> $R/segments.log
if [ -n "${SOUP:-}" ]; then
  CK=$R/wise_a0.75.pth
  if [ ! -f $R/q8/fus_lm0.1_lb0/evaluation/a20_home.predictions.json ] && [ ! -f $R/wise.done ]; then
    rm -f $CK; cd $USR2_ROOT; $PY $C/usr2_ft_v1.py wise --ckpt $BASE --split-root $SR --run-dir $R --ft $(cat $SOUP/ingredients.txt) --alpha 0.75
    [ -s $CK ] && touch $R/wise.done  # a preempted partial build is redone, never decoded
  fi
fi
[ -n "${CK:-}" ] || { echo "need CK or SOUP"; exit 2; }
cd $USR2_ROOT
for P in fp32 q8; do
  EX=""; [ $P = q8 ] && EX="--sim-int8 --fp16"
  [ -f $R/$P/fus_lm0.1_lb0/evaluation/a20_home.predictions.json ] && continue
  rm -rf $R/$P  # requeue mid-precision: redo plain + fusion together (usr2_eval skips roles already written)
  PYTHONPATH=$SV/a28/pydeps $PY $T/usr2_eval.py --ckpt $CK --backbone resnet_transformer_huge --modality v --split-root $SR \
    --roles a20_home --run-dir $R/$P --beam 10 --ctc-weight 0.1 --nbest 5 --nbest-keep 20 --qwen-fusion $SV/models/Qwen2.5-0.5B \
    --fusion-delayed --fusion-ctx $SV/a28/ctx/app45_ctx_a20.json --fusion-grid 0.1:0 --time-decode $EX
done
[ -n "${SOUP:-}" ] && rm -f $R/wise_a0.75.pth $R/wise.done
echo "a28 decode $NAME done $(date)"
