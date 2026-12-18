#!/bin/bash
# wait for the 3 split qatar seg1 chunks (CK 2,5,8 of 9 = chunk 2 of 3), concat into align_seg1/align_2025_qatar_2.csv, then run waiter.sh (chain)
cd /scratch/pa2753/f1/work/o2
while [ $(ls align_q9/align_2025_qatar_*.csv 2>/dev/null | wc -l) -lt 3 ]; do
  grep -ls "Traceback\|DUE TO TIME LIMIT" logs/align_f1o2_q9_*.out 2>/dev/null | grep -q . && { echo "FAIL q9" >> status.txt; exit 1; }
  echo "$(date +%H:%M) q9 $(ls align_q9/*.csv 2>/dev/null | wc -l)/3" > progress.txt; sleep 60; done
/scratch/pa2753/f1/env/bin/python -I -c "import pandas as pd; pd.concat([pd.read_csv(f\"align_q9/align_2025_qatar_{k}.csv\") for k in (2,5,8)]).to_csv(\"align_seg1/align_2025_qatar_2.csv\", index=False)"
echo "q9 merged $(date)" >> status.txt
exec ./waiter.sh
