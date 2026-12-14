#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --partition=a100_short
#SBATCH --output=/gpfs/scratch/pa2753/synvid/a26/bp/logs/%x_%j.out
# PLAN 7.26b B-port on BigPurple: a24x/code/t.sbatch with the BigPurple header (paths, DATA_REMAP to the Torch mirror) and
# XJ = extra training rows (--extra-train-jsonl; "none" = no rows). Otherwise identical.
# PLAN 7.24a training job. a25_t.sbatch / d_t.sbatch / a23_t6.sbatch flags with NO defaults: every variable below must be
# set (abort otherwise) and is printed to segments.log. Trainer copies in a24x/code (patch_a24x.py, md5 in patch_md5.json).
#   ARM SEED            run dir a25/runs/$ARM/seed$SEED (so a24x soup.sbatch / the chain read it like every a25 arm)
#   TRAINER  v1 | d     a24x/code/usr2_ft_v1.py (real only) | a24x/code/usr2_ft_d.py (synthetic share)
#   LR UPDATES WARMUP EVAL_EVERY
#   SHARE SYN SYN_END   d only (v1: SHARE=0 SYN=none SYN_END=0)
#   FREEZE  none | fe | enc   d only (--syn-freeze-fe / --syn-freeze-enc)
#   PHOTO   on | off | wide   (--aug-photo / none / --aug-photo --aug-photo-wide)
# Eval per seed: WiSE 0.75 only (as a23_t6.sbatch, T0t); best.pth kept for the soup. Resumable (preemptible / requeue).
set -eo pipefail
SV=/gpfs/scratch/pa2753/synvid
export USR2_ROOT=$SV/ext/usr2_e9e9c94 DASR_SRC=$SV/ext/dasr_metrics DATA_REMAP="/scratch/=$SV/mirror/scratch/"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
A=$SV/a25; C=$SV/v1/code; CX=$SV/a24x/code; PY=$SV/envs/usr2/bin/python; CK=$SV/models/usr2/vsr_huge_hr.pth; SR=$A/split
for v in ARM SEED TRAINER LR UPDATES WARMUP EVAL_EVERY SHARE SYN SYN_END FREEZE PHOTO XJ; do
  [ -n "${!v}" ] || { echo "unset $v"; exit 2; }
done
case $PHOTO in on) PH="--aug-photo";; off) PH="";; wide) PH="--aug-photo --aug-photo-wide";; *) echo "PHOTO $PHOTO"; exit 2;; esac
case $TRAINER in
  v1) [ "$SHARE" = 0 ] && [ "$SYN" = none ] && [ "$SYN_END" = 0 ] && [ "$FREEZE" = none ] || { echo "v1 takes no synthetic flags"; exit 2; }
      TP=$CX/usr2_ft_v1.py; EXTRA="";;
  d)  [ -f "$SYN" ] || { echo "no manifest $SYN"; exit 2; }
      TP=$CX/usr2_ft_d.py; EXTRA="--syn-jsonl $SYN --syn-share $SHARE --syn-start 0 --syn-end $SYN_END"
      case $FREEZE in none) ;; fe) EXTRA="$EXTRA --syn-freeze-fe";; enc) EXTRA="$EXTRA --syn-freeze-enc";; *) echo "FREEZE $FREEZE"; exit 2;; esac;;
  *) echo "TRAINER $TRAINER"; exit 2;;
esac
[ "$XJ" = none ] || { [ -f "$XJ" ] || { echo "no XJ manifest $XJ"; exit 2; }; EXTRA="$EXTRA --extra-train-jsonl $XJ"; }
R=$A/runs/$ARM/seed$SEED; mkdir -p $R
echo "a24x ARM=$ARM SEED=$SEED TRAINER=$TRAINER LR=$LR UPDATES=$UPDATES WARMUP=$WARMUP EVAL_EVERY=$EVAL_EVERY SHARE=$SHARE SYN=$SYN SYN_END=$SYN_END FREEZE=$FREEZE PHOTO=$PHOTO XJ=$XJ xj_md5=$([ "$XJ" = none ] || md5sum $XJ | cut -c1-32) trainer_md5=$(md5sum $TP | cut -c1-32) s3d_md5=$(md5sum $CX/s3d_video.py | cut -c1-32) host=$(hostname) job=$SLURM_JOB_ID $(date)" >> $R/segments.log
nvidia-smi --query-gpu=name --format=csv,noheader | tee -a $R/segments.log; cd $USR2_ROOT
if [ ! -f $R/train_done.json ]; then
  $PY $TP train --ckpt $CK --split-root $SR --run-dir $R --seg longest --updates $UPDATES --eval-every $EVAL_EVERY --warmup $WARMUP \
    --accum 4 --lr $LR --seed $SEED --video-aug --train-role t_s3_train --extra-train-roles t_s3ov_train 't_real_all*4' \
    --aug-speed 0.85,1.15 --aug-trunc 0.3 --aug-affine 4,3,0.05 $PH --val-role t_val65 --resume-every-min 5 $EXTRA
fi
ROLES="a20_home a19_s3_oov a19_s3ov_test a19_s3_test a21_v34_test t_val65"
[ -f $R/a0.75/summary.json ] || [ -f $R/wise_a0.75.pth ] || $PY $C/usr2_ft_v1.py wise --ckpt $CK --split-root $SR --run-dir $R --ft $R/best.pth --alpha 0.75
[ -f $R/a0.75/summary.json ] || $PY $C/usr2_eval.py --ckpt $R/wise_a0.75.pth --backbone resnet_transformer_huge --modality v \
    --split-root $SR --beam 10 --ctc-weight 0.1 --nbest 5 --nbest-keep 20 --roles $ROLES --run-dir $R/a0.75
rm -f $R/wise_a0.75.pth $R/resume*.pt
echo "a26 bp $ARM seed $SEED done $(date)"
