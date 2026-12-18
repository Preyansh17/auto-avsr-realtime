#!/bin/bash
#SBATCH -J f1b_pxeval
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 1:00:00
#SBATCH -o /scratch/pa2753/f1/work/proxy/logs/eval_%x_%j.out
set -euo pipefail
R=/scratch/pa2753/f1; W=$R/work/proxy; PY=$R/env/bin/python
mkdir -p $W/logs $W/eval
$PY -u -I $W/prep_rows.py
cd $R/repo_b
for S in ho oof; do
  P=$R/preds/end_stack; ST=$W/stack; RW=$W/rows
  if [ $S = ho ]; then E4=$P/ho_rows_v4e.csv; else E4=$P/oof_rows_v4e.csv; fi
  echo "=== $S"
  $PY -u -I analysis/addon_eval.py $R/data $S $W/eval a1=$RW/${S}_a1.csv v4e=$E4 v4h=$ST/${S}_v4h.csv v4r=$ST/${S}_v4r.csv candA=$RW/${S}_candA.csv candB=$RW/${S}_candB.csv v4b=$RW/${S}_v4b.csv
done
