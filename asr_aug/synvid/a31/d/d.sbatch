#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=6:00:00
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --output=/scratch/pa2753/synvid/a31/logs/%x_%j.out
# PLAN 7.31.7 D: arXiv 2612.05183 Sec. 6 defect probes on the Torch T0 reference soup T0t (a25/runs/T0t/soup; the BigPurple T0 soup ingredients are not on Torch, WiSE 0.75 rebuilt from its ingredients):
# one d_decode.py call per view on the 193 in-home clips (plain decode, beam 10, CTC 0.1), then d_read.py. Restart-safe.
set -eo pipefail
SV=/scratch/pa2753/synvid; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export USR2_ROOT=$D/code/third_party/usr2_e9e9c94 DASR_SRC=$D/code/hpc/third_party/dasr_metrics PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
A=$SV/a25; C=$SV/v1/code; X=$SV/a31/code; PY=$SV/envs/usr2/bin/python; CK=$SV/models/usr2/vsr_huge_hr.pth; SR=$A/split
S=$A/runs/T0t/soup; O=$SV/a31/d/T0t_soup; mkdir -p $O
nvidia-smi --query-gpu=name --format=csv,noheader | tee -a $O/gpu.txt; cd $USR2_ROOT
[ -f $O/wise_a0.75.pth ] || $PY $C/usr2_ft_v1.py wise --ckpt $CK --split-root $SR --run-dir $O --ft $(cat $S/ingredients.txt) --alpha 0.75
for v in ${VIEWS:-id j1 j3 st5 br6 mb3 md60 ds0.5 ds0.67 ds0.4 jq30 lp2}; do
  [ -s $O/$v/evaluation/a20_home.predictions.json ] && continue
  $PY $X/d_decode.py --ckpt $O/wise_a0.75.pth --split-root $SR --roles a20_home --run-dir $O/$v --views $v --bn stock --beam 10 --ctc-weight 0.1 --nbest 5 --nbest-keep 20
done
rm -f $O/wise_a0.75.pth; $PY $X/d_read.py $O; echo "a31 D done $(date)"
