#!/bin/bash
#SBATCH -J f1o2_pa
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 2:00:00
#SBATCH -o /scratch/pa2753/f1/work/o2/logs/pa_%j.out
# O2 path_audio RATE=1 (oof/holdout/build) on the lap-vote A1 inputs; same settings as work/v5m_torch/pa.sbatch. Anchors pinned later (v5m rows).
set -euo pipefail
source /scratch/pa2753/f1/work/o2/env.sh
mkdir -p $W/pa; cd $REPO
[ -f $W/pa/oof_rows_v4e.csv ] || env -u MAXDEV -u WE -u SAVE RATE=1 FSFE=1 WF=0.5 W=0.7 ROWS_OUT=$W/pa/oof_rows_v4e.csv \
  $PY -u -I analysis/path_audio.py oof $DATA $A1_OOF $SPEED_FOLDS $REPO/splits/folds.csv
[ -f $W/pa/ho_rows_v4e.csv ] || env -u MAXDEV -u WE -u SAVE RATE=1 FSFE=1 WF=0.5 W=0.7 ROWS_OUT=$W/pa/ho_rows_v4e.csv \
  $PY -u -I analysis/path_audio.py holdout $DATA $A1_HO $SPEED_TEST
[ -f $W/pa/sub_v4e_pathaudio_ends.csv ] || env -u MAXDEV -u SAVE -u ROWS_OUT RATE=1 W=0.7 FSFE=1 WF=0.5 WE=1 \
  $PY -u -I analysis/path_audio.py build $DATA $A1_TEST $SPEED_TEST $W/pa/sub_v4e_pathaudio_ends.csv seen
touch $W/pa/.done; echo "pa done $(date)"
