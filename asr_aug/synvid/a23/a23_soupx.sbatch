#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=2:00:00
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --output=/scratch/pa2753/synvid/a23/logs/%x_%j.out
# PLAN 7.23.6: a25_soup.sbatch with a seed list: uniform soup of a25/runs/$ARM/seed{$SEEDS}/best.pth + WiSE 0.75, eval as a25.
# env ARM, SEEDS (space-separated), NAME (soup dir name under a25/runs/$ARM/).
set -eo pipefail
SV=/scratch/pa2753/synvid; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export USR2_ROOT=$D/code/third_party/usr2_e9e9c94 DASR_SRC=$D/code/hpc/third_party/dasr_metrics PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
A=$SV/a25; C=$SV/v1/code; PY=$SV/envs/usr2/bin/python; CK=$SV/models/usr2/vsr_huge_hr.pth; SR=$A/split; ARM=${ARM:?}; NAME=${NAME:?}
R=$A/runs/$ARM/$NAME; mkdir -p $R; FT=""
for s in ${SEEDS:?}; do [ -f $A/runs/$ARM/seed$s/best.pth ] || { echo "missing seed $s"; exit 2; }; FT="$FT $A/runs/$ARM/seed$s/best.pth"; done
echo "$FT" | tr ' ' '\n' | grep . > $R/ingredients.txt; nvidia-smi --query-gpu=name --format=csv,noheader; cd $USR2_ROOT
[ -f $R/a0.75/summary.json ] && { echo "done already"; exit 0; }
[ -f $R/wise_a0.75.pth ] || $PY $C/usr2_ft_v1.py wise --ckpt $CK --split-root $SR --run-dir $R --ft $FT --alpha 0.75
$PY $C/usr2_eval.py --ckpt $R/wise_a0.75.pth --backbone resnet_transformer_huge --modality v --split-root $SR --beam 10 \
  --ctc-weight 0.1 --nbest 5 --nbest-keep 20 --roles a20_home a19_s3_oov a19_s3ov_test a19_s3_test a21_v34_test t_val65 --run-dir $R/a0.75
rm -f $R/wise_a0.75.pth; echo "a23 soupx $ARM $NAME done $(date)"
