#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --output=/scratch/pa2753/synvid/a29/logs/%x_%j.out
# PLAN 7.31 LX / LH on Torch: the Torch twin of BigPurple a29/code/bp29s_t.sbatch (7.27a.2 A3 = 7.29 LODO recipe + 10 % synthetic via the
# a24x D trainer usr2_ft_d.py), Torch paths. env ARM FOLD SEED SYN.
set -eo pipefail
SV=/scratch/pa2753/synvid; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export USR2_ROOT=$D/code/third_party/usr2_e9e9c94 DASR_SRC=$D/code/hpc/third_party/dasr_metrics
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
PY=$SV/envs/usr2/bin/python; CK=$SV/models/usr2/vsr_huge_hr.pth; SR=$SV/a29/split
SEED=${SEED:?}; ARM=${ARM:?}; FOLD=${FOLD:?}; SYN=${SYN:?}; [ -s $SYN ] || { echo "no $SYN"; exit 2; }; TP=$SV/a24x/code/usr2_ft_d.py; R=$SV/a29/runs/$ARM/seed$SEED; mkdir -p $R
[ -s $SR/roles/ih_$FOLD.jsonl ] || { echo "missing role ih_$FOLD"; exit 2; }
echo "ARM=$ARM FOLD=$FOLD SEED=$SEED host=$(hostname) job=$SLURM_JOB_ID cluster=torch trainer=$(md5sum $TP | cut -c1-8) syn=$SYN syn_md5=$(md5sum $SYN | cut -c1-8) share=0.10 $(date)" >> $R/segments.log
nvidia-smi --query-gpu=name --format=csv,noheader | tee -a $R/segments.log; cd $USR2_ROOT
if [ ! -f $R/train_done.json ]; then
  $PY $TP train --ckpt $CK --split-root $SR --run-dir $R --seg longest --updates 1000 --eval-every 100 --warmup 100 \
    --accum 4 --lr 2e-5 --seed $SEED --video-aug --train-role t_s3_train --extra-train-roles t_s3ov_train 't_real_all*4' "ih_$FOLD*4" \
    --aug-speed 0.85,1.15 --aug-trunc 0.3 --aug-affine 4,3,0.05 --aug-photo --val-role t_val65 --resume-every-min 5 --syn-jsonl $SYN --syn-share 0.10 --syn-start 0 --syn-end 0
fi
rm -f $R/resume*.pt; echo "a31 torch $ARM seed $SEED done $(date)"
