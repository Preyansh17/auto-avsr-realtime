#!/bin/bash
#SBATCH -J f1b_v5msp
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 0:40:00
#SBATCH -o /scratch/pa2753/f1/work/v5m_torch/logs/spd_%x_%j.out
set -euo pipefail
source /scratch/pa2753/f1/work/v5m_torch/env.sh
D=$W/out_testspeed; mkdir -p $D/anchors $D/preds/end_stack; cd $D
cp $W/out_base/sub_v5l.csv .; cp $W/anchors/anchors_test.npz anchors/
ln -sfn $REPO repo; ln -sfn $R/data data; ln -sf $OVERLAP_DETECT preds/end_stack/overlap_detect.csv
OVERLAP=$OVERLAP_DETECT REL=0.02 SB=3 PATH_ANCHOR=0 OMP_NUM_THREADS=16 $PY -u -I repo/src/anchor_seen.py $R/data $THUMBS sub_v5l.csv $R/preds/audio_speed/test_speed.npz anchors test
mv anchors/seen_anchor_rows.csv anchors/rows_v5l.csv
$PY -I repo/analysis/merge_anchor_rows.py sub_v5l.csv anchors/rows_v5l.csv sub_v5m_raw.csv
$PY -I repo/analysis/seam_fix.py sub_v5m_raw.csv sub_v5m.csv
md5sum anchors/rows_v5l.csv sub_v5m.csv
