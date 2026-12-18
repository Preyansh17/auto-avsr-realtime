#!/usr/bin/env bash
# usage: run_pa.sh name=npz [name=npz ...]  -> WORK/pa/<name>_r0.csv (+ log), <name>_r1.csv (RATE=1); exactly the v4e / v4l holdout commands
set -u
R=/scratch/pa2753/f1; W=$R/work/lb_attr/stress; PY=$R/env/bin/python
mkdir -p $W/pa
one() {  # name npz rate
  name=$1; npz=$2; rate=$3
  if [ "$rate" = 1 ]; then RE="RATE=1"; else RE="RATE_UNSET=1"; fi
  cd $R/repo && env -u RATE -u MAXDEV -u WE -u SAVE $RE FSFE=1 WF=0.5 W=0.7 ROWS_OUT=$W/pa/${name}_r${rate}.csv OMP_NUM_THREADS=2 \
     $PY -u -I analysis/path_audio.py holdout $R/data $R/bundle/v3_bundle/a1_v3_refine2/holdout.parquet $npz > $W/pa/${name}_r${rate}.log 2>&1
}
export -f one; export R W PY
for s in "$@"; do n=${s%%=*}; p=${s#*=}; echo "$n $p 0"; echo "$n $p 1"; done | xargs -P 8 -L 1 bash -c 'one $0 $1 $2'
for f in $W/pa/*.log; do echo "--- $f"; cat $f | head -4; done
