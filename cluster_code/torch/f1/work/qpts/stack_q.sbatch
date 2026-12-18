#!/bin/bash
#SBATCH -J f1b_qpts
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 1:00:00
#SBATCH -o /scratch/pa2753/f1/work/qpts/logs/stack_%x_%j.out
# end_stack (v5m settings, = work/v5m_torch/stack.sh) via the patched copy work/qpts/repo/analysis/end_stack.py (per-clip dumps PC_DUMP).
# QTAG=base: 3 align dirs (reproduces v5m_torch stacker); QTAG=qpts: + align_qpts_mlpe as 4th dir (v4i style, al3_ prefix, path-point features).
set -euo pipefail
source /scratch/pa2753/f1/work/v5m_torch/env.sh
Q=$R/work/qpts; QTAG=${QTAG:?}
AL=$ALIGN_ROOT/align_seg2full:$ALIGN_ROOT/align_seg1full:$ALIGN_ROOT/align_seg4full
[ "$QTAG" = qpts ] && AL=$AL:$W/align_qpts_mlpe
mkdir -p $Q/$QTAG; cd $Q/repo
env -u NOISE_TR -u NOISE -u ALIGN_KS -u RATE OMP_NUM_THREADS=16 ITER=600 LR=0.03 LEAF=63 AUD=0 FIT=1 PATH_STACK=1 BEST_A=1.0 A=1.0 ALIGN="$AL" PATH_TARGET_DT=0.02 \
  PC_DUMP=$Q/$QTAG/pc $PY -u -I analysis/end_stack.py $DATA $W/pa/oof_rows_v4e.csv $SPEED_FOLDS $W/pa/ho_rows_v4e.csv $SPEED_TEST \
  $W/pa/sub_v4e_pathaudio_ends.csv $Q/$QTAG/stack_$QTAG.csv 2>&1 | tee $Q/$QTAG/stack_$QTAG.log
md5sum $Q/$QTAG/stack_$QTAG.csv
