#!/bin/bash
#SBATCH --job-name=bp_a21_smoke
#SBATCH --partition=a100_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0:45:00
#SBATCH --output=/gpfs/scratch/pa2753/synvid/logs/%x_%j.out
# Smoke test of the BigPurple training path (bp_train.sbatch): 20 updates on a20_R_train only, then decode one role.
set -eo pipefail
SV=/gpfs/scratch/pa2753/synvid; C=$SV/v1/code; PY=$SV/envs/usr2/bin/python
export USR2_ROOT=$SV/ext/usr2_e9e9c94 DASR_SRC=$SV/ext/dasr_metrics PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
export DATA_REMAP="/scratch/=$SV/mirror/scratch/"
CK=$SV/models/usr2/vsr_huge_hr.pth; SR=$SV/a20/split; R=$SV/a21/smoke; rm -rf $R; mkdir -p $R
nvidia-smi --query-gpu=name --format=csv,noheader; cd $USR2_ROOT
$PY $C/usr2_ft_v1.py train --ckpt $CK --split-root $SR --run-dir $R --seg longest --updates 20 --eval-every 10 \
  --warmup 5 --accum 4 --lr 2e-5 --seed 1 --video-aug --aug-affine 4,3,0.05 --aug-photo --aug-speed 0.85,1.15 \
  --aug-trunc 0.3 --train-role a20_R_train --val-role v0_val --resume-every-min 5
$PY $C/usr2_eval.py --ckpt $R/best.pth --backbone resnet_transformer_huge --modality v --split-root $SR --beam 10 \
  --ctc-weight 0.1 --nbest 5 --nbest-keep 20 --roles a19_s3_test --run-dir $R/a1.0
cat $R/a1.0/summary.json | head -c 600; rm -f $R/*.pth $R/resume*.pt
