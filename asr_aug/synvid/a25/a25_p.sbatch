#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --open-mode=append
# A25 7.19: two-stage (pre-train -> Tianyu fine-tune) on Tianyu's split. Stage 2 = a25_t.sbatch recipe exactly (T train,
# val65, 1,000 updates, augall) started from a stage-1 checkpoint; WiSE 0.75 / 1.0 with the released USR 2.0 as in F1.
#   ARM=PS  stage 1 = the 532 synthetic clips only (role t_syn570), same flags, 1,000 updates, checkpoint on val65
#   ARM=PM  stage 1 = existing a25 run v4s570/seed$SEED (T train + 532 synthetic, 1,000 updates)
#   ARM=PC  stage 1 = existing a25 run T0/seed$SEED (T train only, 1,000 updates) - matched-updates control
# usage: sbatch --export=ALL,SEED=1,ARM=PS a25_p.sbatch
set -eo pipefail
if [ -d /gpfs/scratch/pa2753 ]; then
  SV=/gpfs/scratch/pa2753/synvid; export USR2_ROOT=$SV/ext/usr2_e9e9c94 DASR_SRC=$SV/ext/dasr_metrics DATA_REMAP="/scratch/=$SV/mirror/scratch/"
else
  SV=/scratch/pa2753/synvid; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
  export USR2_ROOT=$D/code/third_party/usr2_e9e9c94 DASR_SRC=$D/code/hpc/third_party/dasr_metrics
fi
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
A=$SV/a25; C=$SV/v1/code; PY=$SV/envs/usr2/bin/python; CK=$SV/models/usr2/vsr_huge_hr.pth; SR=$A/split
SEED=${SEED:?}; ARM=${ARM:?}; R=$A/runs/$ARM/seed$SEED; mkdir -p $R
AUG="--video-aug --aug-speed 0.85,1.15 --aug-trunc 0.3 --aug-affine 4,3,0.05 --aug-photo"
COMMON="--split-root $SR --seg longest --updates 1000 --eval-every 100 --warmup 100 --accum 4 --lr 2e-5 --seed $SEED --val-role t_val65 --resume-every-min 5"
echo "ARM=$ARM SEED=$SEED host=$(hostname) job=$SLURM_JOB_ID $(date)" >> $R/segments.log
nvidia-smi --query-gpu=name --format=csv,noheader | tee -a $R/segments.log; cd $USR2_ROOT
case $ARM in
  PS) mkdir -p $R/stage1
      [ -f $R/stage1/train_done.json ] || $PY $C/usr2_ft_v1.py train --ckpt $CK --run-dir $R/stage1 $COMMON $AUG --train-role t_syn570
      INIT=$R/stage1/best.pth ;;
  PM) INIT=$A/runs/v4s570/seed$SEED/best.pth ;;
  PC) INIT=$A/runs/T0/seed$SEED/best.pth ;;
  *) echo "unknown ARM $ARM"; exit 2 ;;
esac
[ -f $R/train_done.json ] || { [ -f $INIT ] || { echo "missing stage-1 checkpoint $INIT"; exit 2; }; }
echo "stage 2 init $INIT" >> $R/segments.log
[ -f $R/train_done.json ] || $PY $C/usr2_ft_v1.py train --ckpt $INIT --run-dir $R $COMMON $AUG \
  --train-role t_s3_train --extra-train-roles t_s3ov_train 't_real_all*4'
ROLES="a20_home a19_s3_oov a19_s3ov_test a19_s3_test a21_v34_test t_val65"
[ -f $R/a0.75/summary.json ] || [ -f $R/wise_a0.75.pth ] || $PY $C/usr2_ft_v1.py wise --ckpt $CK --split-root $SR --run-dir $R --ft $R/best.pth --alpha 0.75
for a in 0.75 1.0; do
  M=$R/best.pth; [ $a = 0.75 ] && M=$R/wise_a0.75.pth
  [ -f $R/a$a/summary.json ] || $PY $C/usr2_eval.py --ckpt $M --backbone resnet_transformer_huge --modality v \
    --split-root $SR --beam 10 --ctc-weight 0.1 --nbest 5 --nbest-keep 20 --roles $ROLES --run-dir $R/a$a
done
rm -f $R/wise_a0.75.pth $R/resume*.pt $R/stage1/resume*.pt $R/stage1/best.pth
echo "a25 $ARM seed $SEED done $(date)"
