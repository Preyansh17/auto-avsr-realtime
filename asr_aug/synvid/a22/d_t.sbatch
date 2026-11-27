#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --open-mode=append
# PLAN 7.22 D: a25_t.sbatch with usr2_ft_d.py (controlled synthetic share). env ARM (run name under a25/runs), SEED,
# SYN (synthetic manifest), SHARE, START (default 0), RAMP=1 (linear ramp), DBN=1 (BN running stats from real clips only).
# Original header:
# A25 (PLAN 7.18): Tianyu v1.8 recipe on his split (s3deliver: dc_s3_train + dc_s3ov_train + dc_real_all x4, checkpoint on
# val65), exact s3d_ft.sbatch flags of final_real4_augall, plus optional extra rows a25/man/$ARM.jsonl (x1). ARM=T0 = no
# extra rows. Runs on Torch or BigPurple (paths picked by host; BigPurple reads Torch paths through DATA_REMAP).
# Eval per seed: best.pth (a1.0) and WiSE 0.75 (a0.75), beam 10, CTC 0.1, n-best kept 20 (for the Qwen chain).
# best.pth is kept for the soup (a25_soup.sbatch). usage: sbatch --export=ALL,SEED=1,ARM=T0 a25_t.sbatch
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
EXTRA="--syn-jsonl ${SYN:?} --syn-share ${SHARE:?} --syn-start ${START:-0}"; [ "${RAMP:-0}" = 1 ] && EXTRA="$EXTRA --syn-ramp"; [ "${DBN:-0}" = 1 ] && EXTRA="$EXTRA --dbn"
[ -f $SYN ] || { echo "no manifest $SYN"; exit 2; }; echo "D flags: $EXTRA" >> $R/segments.log
echo "ARM=$ARM SEED=$SEED host=$(hostname) job=$SLURM_JOB_ID $(date)" >> $R/segments.log
nvidia-smi --query-gpu=name --format=csv,noheader | tee -a $R/segments.log; cd $USR2_ROOT
if [ ! -f $R/train_done.json ]; then
  $PY $C/usr2_ft_d.py train --ckpt $CK --split-root $SR --run-dir $R --seg longest --updates 1000 --eval-every 100 --warmup 100 \
    --accum 4 --lr 2e-5 --seed $SEED --video-aug --train-role t_s3_train --extra-train-roles t_s3ov_train 't_real_all*4' \
    --aug-speed 0.85,1.15 --aug-trunc 0.3 --aug-affine 4,3,0.05 --aug-photo --val-role t_val65 --resume-every-min 5 $EXTRA
fi
ROLES="a20_home a19_s3_oov a19_s3ov_test a19_s3_test a21_v34_test t_val65"
[ -f $R/a0.75/summary.json ] || [ -f $R/wise_a0.75.pth ] || $PY $C/usr2_ft_v1.py wise --ckpt $CK --split-root $SR --run-dir $R --ft $R/best.pth --alpha 0.75
for a in 0.75 1.0; do
  M=$R/best.pth; [ $a = 0.75 ] && M=$R/wise_a0.75.pth
  [ -f $R/a$a/summary.json ] || $PY $C/usr2_eval.py --ckpt $M --backbone resnet_transformer_huge --modality v \
    --split-root $SR --beam 10 --ctc-weight 0.1 --nbest 5 --nbest-keep 20 --roles $ROLES --run-dir $R/a$a
done
rm -f $R/wise_a0.75.pth $R/resume*.pt
echo "a25 $ARM seed $SEED done $(date)"
