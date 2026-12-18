#!/usr/bin/env bash
R=/scratch/pa2753/f1; W=$R/work/lb_attr/stress; PY=$R/env/bin/python
cd $W
$PY -u -I perturb.py s0:0:0.9953:1000:0:3 cal:0.03:0.9953:1000:0:3 s15:0.045:0.9953:1000:0:3 shh:0.03:0.9953:1000:0.035:1.5 shm:0.03:0.9953:1000:0.07:1.5
bash run_pa.sh s0=$W/npz/stress_s0.npz cal=$W/npz/stress_cal.npz s15=$W/npz/stress_s15.npz shh=$W/npz/stress_shh.npz shm=$W/npz/stress_shm.npz
md5sum $W/pa/clean_r0.csv $R/preds/end_stack/ho_rows_v4e.csv $W/pa/clean_r1.csv $R/preds/end_stack/ho_rows_v4r1.csv
