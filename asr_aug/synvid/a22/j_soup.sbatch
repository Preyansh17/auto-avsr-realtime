#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=2:00:00
#SBATCH --open-mode=append
# PLAN 7.22 B judge J soup (a22/runs/J, splitJ); keeps wise_a0.75.pth = judge J. Original:
# A25 (PLAN 7.18): Tianyu s3d_soup.sbatch on one arm: uniform soup of seeds 1, 3, 7, 42 best.pth, then WiSE alpha 0.75
# (the delivered F1 recipe) and 1.0 with the released USR 2.0; eval as a25_t.sbatch. usage: sbatch --export=ALL,ARM=T0 a25_soup.sbatch
set -eo pipefail
if [ -d /gpfs/scratch/pa2753 ]; then
  SV=/gpfs/scratch/pa2753/synvid; export USR2_ROOT=$SV/ext/usr2_e9e9c94 DASR_SRC=$SV/ext/dasr_metrics DATA_REMAP="/scratch/=$SV/mirror/scratch/"
else
  SV=/scratch/pa2753/synvid; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
  export USR2_ROOT=$D/code/third_party/usr2_e9e9c94 DASR_SRC=$D/code/hpc/third_party/dasr_metrics
fi
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
A=$SV/a22; C=$SV/v1/code; PY=$SV/envs/usr2/bin/python; CK=$SV/models/usr2/vsr_huge_hr.pth; SR=$A/splitJ; ARM=J
R=$A/runs/$ARM/soup; mkdir -p $R; FT=""
for s in 1 3 7 42; do [ -f $A/runs/$ARM/seed$s/best.pth ] || { echo "missing seed $s"; exit 2; }; FT="$FT $A/runs/$ARM/seed$s/best.pth"; done
echo "$FT" | tr ' ' '\n' | grep . > $R/ingredients.txt; nvidia-smi --query-gpu=name --format=csv,noheader; cd $USR2_ROOT
for a in 0.75 1.0; do
  [ -f $R/a$a/summary.json ] && continue
  [ -f $R/wise_a$a.pth ] || $PY $C/usr2_ft_v1.py wise --ckpt $CK --split-root $SR --run-dir $R --ft $FT --alpha $a
  $PY $C/usr2_eval.py --ckpt $R/wise_a$a.pth --backbone resnet_transformer_huge --modality v --split-root $SR --beam 10 \
    --ctc-weight 0.1 --nbest 5 --nbest-keep 20 --roles a20_home a19_s3_oov a19_s3ov_test a19_s3_test a21_v34_test t_val65 --run-dir $R/a$a
  [ $a = 0.75 ] || rm -f $R/wise_a$a.pth  # J keeps wise_a0.75.pth: it is the judge checkpoint
done
echo "a25 soup $ARM done $(date)"
