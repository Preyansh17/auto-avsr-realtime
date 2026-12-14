#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=2:30:00
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --partition=a100_short
#SBATCH --output=/gpfs/scratch/pa2753/synvid/a26/bp/logs/%x_%j.out
# PLAN 7.26b BigPurple copy of a24x/code/soup.sbatch (BigPurple header only).
# PLAN 7.24a soup: a23_soupx.sbatch with an alpha list. Uniform soup of a25/runs/$ARM/seed{$SEEDS}/best.pth, WiSE at each of
# $ALPHAS (0.75 is the frozen one; 1.0 is reported for R), eval as a25. env ARM, SEEDS, NAME, ALPHAS (all required).
set -eo pipefail
SV=/gpfs/scratch/pa2753/synvid
export USR2_ROOT=$SV/ext/usr2_e9e9c94 DASR_SRC=$SV/ext/dasr_metrics DATA_REMAP="/scratch/=$SV/mirror/scratch/" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
A=$SV/a25; C=$SV/v1/code; PY=$SV/envs/usr2/bin/python; CK=$SV/models/usr2/vsr_huge_hr.pth; SR=$A/split
ARM=${ARM:?}; NAME=${NAME:?}; ALPHAS=${ALPHAS:?}
R=$A/runs/$ARM/$NAME; mkdir -p $R; FT=""
for s in ${SEEDS:?}; do [ -f $A/runs/$ARM/seed$s/best.pth ] || { echo "missing seed $s"; exit 2; }; FT="$FT $A/runs/$ARM/seed$s/best.pth"; done
echo "$FT" | tr ' ' '\n' | grep . > $R/ingredients.txt; nvidia-smi --query-gpu=name --format=csv,noheader | tee -a $R/gpu.txt; cd $USR2_ROOT
for a in $ALPHAS; do
  [ -f $R/a$a/summary.json ] && continue
  [ -f $R/wise_a$a.pth ] || $PY $C/usr2_ft_v1.py wise --ckpt $CK --split-root $SR --run-dir $R --ft $FT --alpha $a
  $PY $C/usr2_eval.py --ckpt $R/wise_a$a.pth --backbone resnet_transformer_huge --modality v --split-root $SR --beam 10 \
    --ctc-weight 0.1 --nbest 5 --nbest-keep 20 --roles a20_home a19_s3_oov a19_s3ov_test a19_s3_test a21_v34_test t_val65 --run-dir $R/a$a
  rm -f $R/wise_a$a.pth
done
touch $R/SOUP_DONE; echo "a26 bp soup $ARM $NAME done $(date)"
