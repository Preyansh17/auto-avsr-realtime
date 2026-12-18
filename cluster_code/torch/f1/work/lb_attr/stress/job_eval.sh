#!/usr/bin/env bash
R=/scratch/pa2753/f1; W=$R/work/lb_attr/stress; PY=$R/env/bin/python; E=$R/preds/end_stack
cd $W
SP=""
SP="$SP clean=$R/preds/audio_speed/test_speed.npz|$E/ho_rows_v4e.csv|$E/ho_rows_v4r1.csv|$W/stack_h/stack_clean.csv|$W/stack_l/stack_clean.csv"
for s in s0 cal s15 shh shm; do
  SP="$SP $s=$W/npz/stress_$s.npz|$W/pa/${s}_r0.csv|$W/pa/${s}_r1.csv|$W/stack_h/stack_$s.csv|$W/stack_l/stack_$s.csv"
done
$PY -u -I eval_all.py $SP
