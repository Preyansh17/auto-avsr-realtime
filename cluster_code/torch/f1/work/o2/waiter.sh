#!/bin/bash
# O2 waiter (login node, nohup): when pa + 180 align csvs exist, race-submit chain.sbatch. Status lines -> work/o2/status.txt
cd /scratch/pa2753/f1; O=work/o2
while true; do
  a=$(ls $O/align_seg{1,2,4}/align_*.csv 2>/dev/null | wc -l); p=$([ -f $O/pa/.done ] && echo 1 || echo 0)
  e=$(grep -ls "Traceback\|DUE TO TIME LIMIT" $O/logs/*.out 2>/dev/null | head -3)
  [ -n "$e" ] && { echo "FAIL $e" >> $O/status.txt; exit 1; }
  if [ $a -ge 180 ] && [ $p = 1 ]; then bash repo_b/hpc/race_submit.sh cpu $O/chain.sbatch >> $O/status.txt 2>&1; echo "CHAIN SUBMITTED $(date)" >> $O/status.txt; exit 0; fi
  echo "$(date +%H:%M) align $a/180 pa $p" > $O/progress.txt; sleep 60
done
