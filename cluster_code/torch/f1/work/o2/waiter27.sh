#!/bin/bash
# race: rebuild qatar CK5/9 from CK 5,14,23 of 27; install into align_q9 unless original finished first
cd /scratch/pa2753/f1/work/o2
while [ $(ls align_q27/align_2025_qatar_*.csv 2>/dev/null | wc -l) -lt 3 ]; do [ -s align_q9/align_2025_qatar_5.csv ] && exit 0; sleep 30; done
[ -s align_q9/align_2025_qatar_5.csv ] && exit 0
/scratch/pa2753/f1/env/bin/python -I -c "import pandas as pd; pd.concat([pd.read_csv(f\"align_q27/align_2025_qatar_{k}.csv\") for k in (5,14,23)]).to_csv(\"align_q9/.tmp5.csv\", index=False)"
mv align_q9/.tmp5.csv align_q9/align_2025_qatar_5.csv; echo "q27 installed $(date)" >> status.txt
scancel -n f1o2_q9 2>/dev/null || true
