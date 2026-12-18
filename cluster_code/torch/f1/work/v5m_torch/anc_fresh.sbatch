#!/bin/bash
#SBATCH -J f1b_v5mfr
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 0:40:00
#SBATCH -o /scratch/pa2753/f1/work/v5m_torch/logs/fresh_%x_%j.out
set -euo pipefail
source /scratch/pa2753/f1/work/v5m_torch/env.sh
D=$W/out_fresh; mkdir -p $D/preds/end_stack; cd $D
cp $W/out_base/sub_v5l.csv .
ln -sfn $REPO repo; ln -sfn $R/data data; ln -sf $OVERLAP_DETECT preds/end_stack/overlap_detect.csv
for sp in audio_adapt test_speed; do
  f=$R/preds/audio_adapt/test_speed.npz; [ $sp = test_speed ] && f=$R/preds/audio_speed/test_speed.npz
  mkdir -p an_$sp
  [ $sp = test_speed ] && cp an_audio_adapt/anchors_test.npz an_$sp/
  OVERLAP=$OVERLAP_DETECT REL=0.02 SB=3 PATH_ANCHOR=0 OMP_NUM_THREADS=16 $PY -u -I repo/src/anchor_seen.py $R/data $THUMBS sub_v5l.csv $f an_$sp test
  mv an_$sp/seen_anchor_rows.csv an_$sp/rows_v5l.csv
  md5sum an_$sp/rows_v5l.csv an_$sp/anchors_test.npz
done
