#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --partition=a100_short
#SBATCH --output=/gpfs/scratch/pa2753/synvid/a29/logs/%x_%j.out
# PLAN 7.27a.2 A3: bp29_t.sbatch (7.29 LODO recipe) + 10 % C2 synthetic via the a24x D trainer. env ARM FOLD SEED SYN.
# Base: PLAN 7.29 (BigPurple split): Torch a29/code/a29_t.sbatch with the BigPurple header (paths, DATA_REMAP to the mirror). Same trainer
# copy (a23/code/train md5 48b1410e / s3d eb2657c6), same flags, same split roles (md5-equal), no per-seed eval. env ARM FOLD SEED.
set -eo pipefail
SV=/gpfs/scratch/pa2753/synvid
export USR2_ROOT=$SV/ext/usr2_e9e9c94 DASR_SRC=$SV/ext/dasr_metrics DATA_REMAP="/scratch/=$SV/mirror/scratch/"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
CT=$SV/a23/code/train; PY=$SV/envs/usr2/bin/python; CK=$SV/models/usr2/vsr_huge_hr.pth; SR=$SV/a29/split
SEED=${SEED:?}; ARM=${ARM:?}; FOLD=${FOLD:?}; SYN=${SYN:?}; [ -s $SYN ] || { echo "no $SYN"; exit 2; }; TP=$SV/a24x/code/usr2_ft_d.py; R=$SV/a29/runs/$ARM/seed$SEED; mkdir -p $R
[ -s $SR/roles/ih_$FOLD.jsonl ] || { echo "missing role ih_$FOLD"; exit 2; }
echo "ARM=$ARM FOLD=$FOLD SEED=$SEED host=$(hostname) job=$SLURM_JOB_ID cluster=bigpurple trainer=$(md5sum $TP | cut -c1-8) syn=$SYN syn_md5=$(md5sum $SYN | cut -c1-8) share=0.10 $(date)" >> $R/segments.log
nvidia-smi --query-gpu=name --format=csv,noheader | tee -a $R/segments.log; cd $USR2_ROOT
if [ ! -f $R/train_done.json ]; then
  $PY $TP train --ckpt $CK --split-root $SR --run-dir $R --seg longest --updates 1000 --eval-every 100 --warmup 100 \
    --accum 4 --lr 2e-5 --seed $SEED --video-aug --train-role t_s3_train --extra-train-roles t_s3ov_train 't_real_all*4' "ih_$FOLD*4" \
    --aug-speed 0.85,1.15 --aug-trunc 0.3 --aug-affine 4,3,0.05 --aug-photo --val-role t_val65 --resume-every-min 5 --syn-jsonl $SYN --syn-share 0.10 --syn-start 0 --syn-end 0
fi
rm -f $R/resume*.pt; echo "a29 bp $ARM seed $SEED done $(date)"
