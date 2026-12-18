#!/bin/bash
# post.sh <stacker_test_csv> <out_dir>   assemble (stacker seen rows + 638 exact-footage rows + v4m unseen rows) -> seam fix -> train-footage anchors
# -> merge -> seam fix, exactly as v5m (hpc/v5m_burst.sbatch). Outputs in <out_dir>: sub_v5l_raw.csv sub_v5l.csv anchors/rows_v5l.csv sub_v5m_raw.csv
# (ANCHOR_ROWS=<csv> skips the anchor computation and uses that rows file) and the final sub_v5m.csv (also copied to <out_dir>/final.csv). The anchor speed file is read from $W/anchor_speed.txt (chosen by pa.sbatch).
# Needs ~16 cpu / 64 GB for the anchor step (a few minutes); run in a Slurm job, e.g. race_submit.sh cpu with a wrapper, or sbatch --wrap.
#SBATCH -J f1b_v5mpost
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 1:00:00
set -euo pipefail
source /scratch/pa2753/f1/work/v5m_torch/env.sh
STK=$(readlink -f "${1:?stacker test csv}"); OUT=$(mkdir -p "${2:?out dir}" && cd "$2" && pwd)
case $(cat $W/anchor_speed.txt) in test_speed) SPF=$R/preds/audio_speed/test_speed.npz;; *) SPF=$R/preds/audio_adapt/test_speed.npz;; esac
cp "$STK" $OUT/sub_v4h2_3align.csv
cd $R
echo "=== assemble ($(date '+%T'))"
ROOT=$R OUT=$OUT STEPS=assemble V4J_CSV=$V4M V4J_OUT=$OUT/sub_v5l_raw.csv bash $REPO/hpc/rebuild_v4e_v4j.sh
# seam_fix.py / merge_anchor_rows.py / anchor_seen read paths relative to the cwd (repo/src, data/, preds/end_stack/overlap_detect.csv)
cd $OUT
ln -sfn $REPO repo; ln -sfn $R/data data; mkdir -p preds/end_stack anchors; ln -sf $OVERLAP_DETECT preds/end_stack/overlap_detect.csv
cp -n $W/anchors/anchors_test.npz anchors/   # REUSE: v5m's anchors npz came from its first v4l run (same reuse), see README
echo "=== seam fix"
$PY -I repo/analysis/seam_fix.py sub_v5l_raw.csv sub_v5l.csv
if [ -n "${ANCHOR_ROWS:-}" ]; then   # use a given anchor-rows csv (e.g. v5m'"'"'s own: $R/repo_b/output/a1_mlpe/v5m_anchor_rows_v5l.csv) instead of recomputing
  echo "=== anchors: using $ANCHOR_ROWS"; cp "$ANCHOR_ROWS" anchors/rows_v5l.csv
else
echo "=== anchors (speed $(cat $W/anchor_speed.txt))"
OVERLAP=$OVERLAP_DETECT REL=0.02 SB=3 PATH_ANCHOR=0 OMP_NUM_THREADS=16 $PY -u -I repo/src/anchor_seen.py $R/data $THUMBS sub_v5l.csv $SPF anchors test
mv anchors/seen_anchor_rows.csv anchors/rows_v5l.csv
fi
$PY -I repo/analysis/merge_anchor_rows.py sub_v5l.csv anchors/rows_v5l.csv sub_v5m_raw.csv
$PY -I repo/analysis/seam_fix.py sub_v5m_raw.csv sub_v5m.csv
cp sub_v5m.csv final.csv
echo "=== compare"
$PY -I - sub_v5m.csv $V4M $R/data/train.csv <<'PYEOF'
import sys, pandas as pd
a, b = pd.read_csv(sys.argv[1]).set_index("clip_id"), pd.read_csv(sys.argv[2]).set_index("clip_id")
seen = b.track.isin(set(pd.read_csv(sys.argv[3]).track))
v = [c for c in b.columns if c != "track"]
d = (a[v] - b.loc[a.index, v]).abs()
print("unseen rows identical to v4m:", bool((d[~seen.reindex(a.index).values].max().max()) == 0))
print("seen rows changed vs v4m:", int((d[seen.reindex(a.index).values].max(axis=1) > 1e-6).sum()), "of", int(seen.sum()))
PYEOF
md5sum sub_v5l.csv sub_v5m.csv
