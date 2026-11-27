#!/bin/bash
#SBATCH --job-name=bp_a21
#SBATCH --partition=a100_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --output=/gpfs/scratch/pa2753/synvid/logs/%x_%j.out
#SBATCH --open-mode=append
# BigPurple copy of a21/code/a21_run.sbatch (PLAN 7.14 screen, Preyansh 2026-11-25 "Yes, move training"): same trainer,
# recipe, decode and roles; screen arms only (no P / R / R2k branches). Data = Torch paths mirrored under $SV/mirror,
# mapped by the trainer's DATA_REMAP. Results (a0.75 / a1.0 eval dirs) are copied back to Torch runs2/<arm>/seed<s>
# and scored there. usage: sbatch --export=ALL,SEED=1,ARM=c4s100 bp_train.sbatch
set -eo pipefail
SV=/gpfs/scratch/pa2753/synvid; O=$SV/a21; C=$SV/v1/code; PY=$SV/envs/usr2/bin/python
export USR2_ROOT=$SV/ext/usr2_e9e9c94 DASR_SRC=$SV/ext/dasr_metrics PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
export DATA_REMAP="/scratch/=$SV/mirror/scratch/"
CK=$SV/models/usr2/vsr_huge_hr.pth; SR=$SV/a20/split; SEED=${SEED:?}; ARM=${ARM:?}; R=$O/runs2/$ARM/seed$SEED; mkdir -p $R
UPD=1000
[ -f $O/man/$ARM.jsonl ] || { echo "no manifest for $ARM"; exit 2; }
nvidia-smi --query-gpu=name --format=csv,noheader; cd $USR2_ROOT
if [ ! -f $R/train_done.json ]; then
  $PY $C/usr2_ft_v1.py train --ckpt $CK --split-root $SR --run-dir $R --seg longest --updates $UPD --eval-every 100 \
    --warmup 100 --accum 4 --lr 2e-5 --seed $SEED --video-aug --aug-affine 4,3,0.05 --aug-photo --aug-speed 0.85,1.15 \
    --aug-trunc 0.3 --train-role a20_R_train --val-role v0_val --resume-every-min 5 --extra-train-jsonl $O/man/$ARM.jsonl
fi
[ -f $R/wise_a0.75.pth ] || $PY $C/usr2_ft_v1.py wise --ckpt $CK --split-root $SR --run-dir $R --ft $R/best.pth --alpha 0.75
for a in 0.75 1.0; do
  M=$R/best.pth; [ $a = 0.75 ] && M=$R/wise_a0.75.pth
  [ -f $R/a$a/summary.json ] || $PY $C/usr2_eval.py --ckpt $M --backbone resnet_transformer_huge --modality v \
    --split-root $SR --beam 10 --ctc-weight 0.1 --nbest 5 --nbest-keep 20 \
    --roles a20_home a19_s3_oov a19_s3ov_test a19_s3_test a21_v34_test --run-dir $R/a$a
done
rm -f $R/wise_a0.75.pth $R/best.pth $R/resume*.pt
echo "bp a21 $ARM seed $SEED done"
