#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --output=/scratch/pa2753/synvid/a29/logs/%x_%j.out
# PLAN 7.29 training: T0 recipe exactly as the reference soups T0t / T0tR2 / T0tR3 / T0tR4 (a23_t6.sbatch, a23 trainer copy, OOF 0)
# + the fold's in-home training role x4. Split root a29/split (a25 roles symlinked + ih_<FOLD>). No per-seed eval (soups only).
# env ARM (run dir a29/runs/$ARM), FOLD (L0..L6 / R0..R6), SEED.
set -eo pipefail
SV=/scratch/pa2753/synvid; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export USR2_ROOT=$D/code/third_party/usr2_e9e9c94 DASR_SRC=$D/code/hpc/third_party/dasr_metrics
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
CT=$SV/a23/code/train; PY=$SV/envs/usr2/bin/python; CK=$SV/models/usr2/vsr_huge_hr.pth; SR=$SV/a29/split
SEED=${SEED:?}; ARM=${ARM:?}; FOLD=${FOLD:?}; R=$SV/a29/runs/$ARM/seed$SEED; mkdir -p $R
[ -s $SR/roles/ih_$FOLD.jsonl ] || { echo "missing role ih_$FOLD"; exit 2; }
echo "ARM=$ARM FOLD=$FOLD SEED=$SEED host=$(hostname) job=$SLURM_JOB_ID trainer=$(md5sum $CT/usr2_ft_v1.py | cut -c1-8) $(date)" >> $R/segments.log
nvidia-smi --query-gpu=name --format=csv,noheader | tee -a $R/segments.log; cd $USR2_ROOT
if [ ! -f $R/train_done.json ]; then
  $PY $CT/usr2_ft_v1.py train --ckpt $CK --split-root $SR --run-dir $R --seg longest --updates 1000 --eval-every 100 --warmup 100 \
    --accum 4 --lr 2e-5 --seed $SEED --video-aug --train-role t_s3_train --extra-train-roles t_s3ov_train 't_real_all*4' "ih_$FOLD*4" \
    --aug-speed 0.85,1.15 --aug-trunc 0.3 --aug-affine 4,3,0.05 --aug-photo --val-role t_val65 --resume-every-min 5 --aug-oof 0
fi
rm -f $R/resume*.pt; echo "a29 $ARM seed $SEED done $(date)"
