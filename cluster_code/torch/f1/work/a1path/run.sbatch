#!/bin/bash
#SBATCH -J f1b_a1path
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 1:00:00
#SBATCH -o /scratch/pa2753/f1/work/a1path/log_%j.out
# Direct test: fused-A1 path points vs v5m path points, v5m ends kept (holdout + OOF).
set -euo pipefail
R=/scratch/pa2753/f1; W=$R/work/a1path; PY=$R/env/bin/python
cd $R
$PY -I - <<'PYEOF'
import pandas as pd
R="/scratch/pa2753/f1"; W=R+"/work/a1path"
C=[f"{p}{k}" for k in range(1,7) for p in "xy"]
src={"ho":(R+"/work/addons/base/ho.csv", pd.read_parquet(R+"/repo_b/output/a1_mlpe/a1_holdout.parquet")),
     "oof":(R+"/work/addons/base/oof.csv", pd.read_csv(R+"/repo_b/output/a1_mlpe/a1_oof.csv").set_index("clip_id"))}
for s,(bf,a1) in src.items():
    b=pd.read_csv(bf).set_index("clip_id")[["track","fraction_start","fraction_end"]+C]
    b.to_csv(f"{W}/{s}_base.csv")
    a=a1.reindex(b.index); print(s,len(b),"A1 missing",int(a[C].isna().any(axis=1).sum()))
    a1r=a[["track","fraction_start","fraction_end"]+C].copy(); a1r.to_csv(f"{W}/{s}_a1all.csv")
    for w in (1.0,0.5,0.25):
        v=b.copy(); m=a[C].notna().all(axis=1)
        v.loc[m,C]=(1-w)*b.loc[m,C].to_numpy()+w*a.loc[m,C].to_numpy()
        v.to_csv(f"{W}/{s}_a1path_w{w}.csv")
PYEOF
for s in ho oof; do
  $PY -u -I repo_b/analysis/addon_eval.py data $s $W/eval base=$W/${s}_base.csv a1path_w1=$W/${s}_a1path_w1.0.csv a1path_w05=$W/${s}_a1path_w0.5.csv a1path_w025=$W/${s}_a1path_w0.25.csv a1_all=$W/${s}_a1all.csv
done
