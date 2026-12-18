#!/bin/bash
#SBATCH -J f1b_v5mcd
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 1:00:00
#SBATCH -o /scratch/pa2753/f1/work/v5m_torch/logs/cands_%x_%j.out
set -euo pipefail
source /scratch/pa2753/f1/work/v5m_torch/env.sh
D=$W/out_cands; mkdir -p $D/preds/end_stack; cd $D
cp $W/out_base/sub_v5l.csv .; ln -sfn $REPO repo; ln -sfn $R/data data; ln -sf $OVERLAP_DETECT preds/end_stack/overlap_detect.csv
for n in adabn speed_ft audio_sp1 audio_xy audio_speed_ho; do
  case $n in adabn) f=$R/preds/audio_adapt/adabn/test_speed.npz;; *) f=$R/preds/$n/test_speed.npz;; esac
  mkdir -p an_$n; cp $W/anchors/anchors_test.npz an_$n/
  OVERLAP=$OVERLAP_DETECT REL=0.02 SB=3 PATH_ANCHOR=0 OMP_NUM_THREADS=16 $PY -u -I repo/src/anchor_seen.py $R/data $THUMBS sub_v5l.csv $f an_$n test 2>&1 | grep anchored || true
  $PY -I - an_$n/seen_anchor_rows.csv $n <<PYEOF 2>&1 | grep -v Warn
import sys, pandas as pd
b=pd.read_csv("$R/repo_b/output/a1_mlpe/v5m_anchor_rows_v5l.csv").set_index("clip_id"); a=pd.read_csv(sys.argv[1]).set_index("clip_id")
num=[c for c in b.columns if c!="track"]; i=b.index.intersection(a.index); d=(a.loc[i,num]-b.loc[i,num]).abs()
print(sys.argv[2],"rows",len(a),"missing",len(b.index.difference(a.index)),"differing",int((d.max(axis=1)>1e-9).sum()))
PYEOF
done
