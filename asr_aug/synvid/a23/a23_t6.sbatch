#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --output=/scratch/pa2753/synvid/a23/logs/%x_%j.out
# PLAN 7.23 T6: T0 recipe (a25_t.sbatch flags exactly) + --aug-oof $OOF with the patched trainer copy in a23/code/train.
# Run dir a25/runs/$ARM/seed$SEED so a25_soup.sbatch (ARM=$ARM) builds and evaluates the soup unchanged.
# usage: sbatch --export=ALL,SEED=1,ARM=T6oof,OOF=0.3 a23_t6.sbatch
set -eo pipefail
SV=/scratch/pa2753/synvid; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export USR2_ROOT=$D/code/third_party/usr2_e9e9c94 DASR_SRC=$D/code/hpc/third_party/dasr_metrics
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
A=$SV/a25; C=$SV/v1/code; CT=$SV/a23/code/train; PY=$SV/envs/usr2/bin/python; CK=$SV/models/usr2/vsr_huge_hr.pth; SR=$A/split
SEED=${SEED:?}; ARM=${ARM:?}; OOF=${OOF:?}; R=$A/runs/$ARM/seed$SEED; mkdir -p $R
echo "ARM=$ARM SEED=$SEED OOF=$OOF host=$(hostname) job=$SLURM_JOB_ID $(date)" >> $R/segments.log
nvidia-smi --query-gpu=name --format=csv,noheader | tee -a $R/segments.log; cd $USR2_ROOT
if [ ! -f $R/train_done.json ]; then
  $PY $CT/usr2_ft_v1.py train --ckpt $CK --split-root $SR --run-dir $R --seg longest --updates 1000 --eval-every 100 --warmup 100 \
    --accum 4 --lr 2e-5 --seed $SEED --video-aug --train-role t_s3_train --extra-train-roles t_s3ov_train 't_real_all*4' \
    --aug-speed 0.85,1.15 --aug-trunc 0.3 --aug-affine 4,3,0.05 --aug-photo --val-role t_val65 --resume-every-min 5 --aug-oof $OOF
fi
ROLES="a20_home a19_s3_oov a19_s3ov_test a19_s3_test a21_v34_test t_val65"
[ -f $R/a0.75/summary.json ] || [ -f $R/wise_a0.75.pth ] || $PY $C/usr2_ft_v1.py wise --ckpt $CK --split-root $SR --run-dir $R --ft $R/best.pth --alpha 0.75
[ -f $R/a0.75/summary.json ] || $PY $C/usr2_eval.py --ckpt $R/wise_a0.75.pth --backbone resnet_transformer_huge --modality v \
    --split-root $SR --beam 10 --ctc-weight 0.1 --nbest 5 --nbest-keep 20 --roles $ROLES --run-dir $R/a0.75
rm -f $R/wise_a0.75.pth $R/resume*.pt
echo "a23 T6 $ARM seed $SEED done $(date)"
