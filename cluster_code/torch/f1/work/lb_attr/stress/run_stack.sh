#!/usr/bin/env bash
# usage: run_stack.sh h|l   (h = v4h stacker on v4e rows [RATE unset]; l = v4l stacker on RATE=1 rows)
R=/scratch/pa2753/f1; W=$R/work/lb_attr/stress; PY=$R/env/bin/python
K=$1
SC="s0 cal s15 shh shm"
if [ "$K" = h ]; then OOF=$R/preds/end_stack/oof_rows_v4e.csv; CL=$R/preds/end_stack/ho_rows_v4e.csv; SUF=r0; else OOF=$R/preds/end_stack/oof_rows_v4r.csv; CL=$R/preds/end_stack/ho_rows_v4r1.csv; SUF=r1; fi
CF="clean|$CL|$R/preds/audio_speed/test_speed.npz"
for s in $SC; do CF="$CF;$s|$W/pa/${s}_${SUF}.csv|$W/npz/stress_$s.npz"; done
mkdir -p $W/stack_$K
cd $W/rp && env -u NOISE_TR -u NOISE -u ALIGN_KS -u RATE OMP_NUM_THREADS=16 ITER=600 LR=0.03 LEAF=63 AUD=0 FIT=1 PATH_STACK=1 BEST_A=1.0 A=1.0 \
  ALIGN=$R/preds/align_seg2full:$R/preds/align_seg1full:$R/preds/align_seg4full OUTDIR=$W/stack_$K CONFIGS="$CF" \
  $PY -u -I analysis/end_stack_multi.py $R/data $OOF $R/preds/audio_speed/speed_folds.npz
