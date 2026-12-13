#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=2:00:00
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --output=/scratch/pa2753/synvid/a29/logs/%x_%j.out
# PLAN 7.29 soup: a23_soupx.sbatch on a29/runs: uniform soup of the 4 seeds + WiSE 0.75, eval of the 6 T0 roles (a20_home = all
# 193 in-home clips; the readout keeps only the fold's held-out clips). env ARM, SEEDS, NAME.
set -eo pipefail
SV=/scratch/pa2753/synvid; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export USR2_ROOT=$D/code/third_party/usr2_e9e9c94 DASR_SRC=$D/code/hpc/third_party/dasr_metrics PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
W=$SV/a29/runs; C=$SV/v1/code; PY=$SV/envs/usr2/bin/python; CK=$SV/models/usr2/vsr_huge_hr.pth; SR=$SV/a29/split; ARM=${ARM:?}; NAME=${NAME:?}
R=$W/$ARM/$NAME; mkdir -p $R; FT=""
for s in ${SEEDS:?}; do [ -f $W/$ARM/seed$s/train_done.json ] || { echo "seed $s not done"; exit 2; }; FT="$FT $W/$ARM/seed$s/best.pth"; done
echo "$FT" | tr ' ' '\n' | grep . > $R/ingredients.txt; nvidia-smi --query-gpu=name --format=csv,noheader; cd $USR2_ROOT
[ -f $R/a0.75/summary.json ] && { echo "done already"; exit 0; }
[ -f $R/wise.done ] || { rm -f $R/wise_a0.75.pth; $PY $C/usr2_ft_v1.py wise --ckpt $CK --split-root $SR --run-dir $R --ft $FT --alpha 0.75; [ -s $R/wise_a0.75.pth ] && touch $R/wise.done; }
$PY $C/usr2_eval.py --ckpt $R/wise_a0.75.pth --backbone resnet_transformer_huge --modality v --split-root $SR --beam 10 \
  --ctc-weight 0.1 --nbest 5 --nbest-keep 20 --roles a20_home a19_s3_oov a19_s3ov_test a19_s3_test a21_v34_test t_val65 --run-dir $R/a0.75
rm -f $R/wise_a0.75.pth $R/wise.done; echo "a29 soup $ARM $NAME done $(date)"
