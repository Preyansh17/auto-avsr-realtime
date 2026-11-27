#!/bin/bash
#SBATCH --job-name=a22_d_smoke
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0:40:00
#SBATCH --output=/scratch/pa2753/synvid/a22/logs/%x_%j.out
# PLAN 7.22 D: smoke test of usr2_ft_d.py (40 updates, eval every 20, share 0.5, dbn) on the T split + v4s570 manifest.
set -eo pipefail
SV=/scratch/pa2753/synvid; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export USR2_ROOT=$D/code/third_party/usr2_e9e9c94 DASR_SRC=$D/code/hpc/third_party/dasr_metrics PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
A=$SV/a25; C=$SV/v1/code; PY=$SV/envs/usr2/bin/python; CK=$SV/models/usr2/vsr_huge_hr.pth; R=$SV/a22/runs/smoke; rm -rf $R; mkdir -p $R
cd $USR2_ROOT
$PY $C/usr2_ft_d.py train --ckpt $CK --split-root $A/split --run-dir $R --seg longest --updates 40 --eval-every 20 --warmup 10 \
  --accum 4 --lr 2e-5 --seed 1 --video-aug --train-role t_s3_train --extra-train-roles t_s3ov_train 't_real_all*4' \
  --aug-speed 0.85,1.15 --aug-trunc 0.3 --aug-affine 4,3,0.05 --aug-photo --val-role t_val65 \
  --syn-jsonl $A/man/v4s570.jsonl --syn-share 0.5 --syn-start 10 --dbn
grep -o '"syn_seen": [0-9]*' $R/train_log.jsonl; echo SMOKE DONE
