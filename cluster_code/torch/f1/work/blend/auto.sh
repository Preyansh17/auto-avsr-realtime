#!/bin/bash
# When an O2 bag/donor arm finishes: blend it in (4-way and swap-for-bag5_f07_don), score vs v5r, build test subs.
R=/scratch/pa2753/f1; P=$R/env/bin/python; B=$R/work/blend; N=$R/work/addons/span2_sift; O=$R/work/o2/stack; A2=$R/work/addons2
cd $B
run() {  # $1 = config key (bagdon|don), $2 = arm dir
  k=$1; d=$2; o=$B/auto_$k; echo "$(date +%H:%M) start $k from $d" >> $o/log
  for s in oof ho stack; do
    $P -I blendn.py $o/${s}_w4.csv $N/${s}_shape_w1.0.csv $O/${s}_s.csv $A2/bag5_f07_don/${s}_s.csv $d/${s}_s.csv >> $o/log 2>&1
    $P -I blendn.py $o/${s}_sw.csv $N/${s}_shape_w1.0.csv $O/${s}_s.csv $d/${s}_s.csv >> $o/log 2>&1
  done
  for v in w4 sw; do (cd $R/work/o2 && ANCHOR_ROWS=$R/repo_b/output/a1_mlpe/v5m_anchor_rows_v5l.csv bash post.sh $o/stack_$v.csv $o/out_$v > $o/post_$v.log 2>&1 && cd $R/work/o2/xy && $P -I analysis/exact_xy_copy.py build $o/out_$v/final.csv $o/sub_${k}_$v.csv >> $o/post_$v.log 2>&1) & done
  cd $R/work/addons2/repo_x
  for s in ho oof; do nice -n 5 $P -u -I analysis/addon_eval.py $R/data $s $o/eval v5r=$B/${s}_b3.csv w4=$o/${s}_w4.csv sw=$o/${s}_sw.csv 2>&1 | grep -E "delta|v5r " > $o/eval_$s.txt & done
  wait; cd $B; echo "$(date +%H:%M) DONE $k" >> $o/log
}
while :; do
  for k in bagdon don; do
    [ -d auto_$k ] && continue
    for d in arms/o2_${k} arms/o2_${k}_b arms/o2_${k}_L; do
      if [ -f $d/stack_s.csv ] && [ -f $d/ho_s.csv ] && [ -f $d/oof_s.csv ]; then mkdir auto_$k; run $k $B/$d & break; fi
    done
  done
  [ -d auto_bagdon ] && [ -d auto_don ] && { wait; exit 0; }
  sleep 30
done
