#!/bin/bash
#SBATCH -J f1b_v5mpa
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 3:00:00
#SBATCH -o /scratch/pa2753/f1/work/v5m_torch/logs/pa_%x_%j.out
# v5m chain, part 1 (needs no alignment): exact-footage csv, path_audio RATE=1 oof/holdout/build, v4l anchors with both speed files, speed pick.
set -euo pipefail
source /scratch/pa2753/f1/work/v5m_torch/env.sh
cd $W
mkdir -p pa; M=$R/repo_b/output/a1_mlpe
echo "=== exact footage ($(date '+%T'))"
[ -f $EXACT_CSV ] || { ROOT=$R OUT=$W/tmp_exact V4J_CSV=$R/preds/sub/sub_v4j_unseenstack.csv STEPS=derive_exact bash $REPO/hpc/rebuild_v4e_v4j.sh; cp $W/tmp_exact/exact_footage_638_derived.csv $EXACT_CSV; }
md5sum $EXACT_CSV
cd $REPO
echo "=== path_audio RATE=1 ($(date '+%T'))"
[ -f $W/pa/oof_rows_v4e.csv ] || env -u MAXDEV -u WE -u SAVE RATE=1 FSFE=1 WF=0.5 W=0.7 ROWS_OUT=$W/pa/oof_rows_v4e.csv \
  $PY -u -I analysis/path_audio.py oof $DATA $A1_OOF $SPEED_FOLDS $REPO/splits/folds.csv
[ -f $W/pa/ho_rows_v4e.csv ] || env -u MAXDEV -u WE -u SAVE RATE=1 FSFE=1 WF=0.5 W=0.7 ROWS_OUT=$W/pa/ho_rows_v4e.csv \
  $PY -u -I analysis/path_audio.py holdout $DATA $A1_HO $SPEED_TEST
[ -f $W/pa/sub_v4e_pathaudio_ends.csv ] || env -u MAXDEV -u SAVE -u ROWS_OUT RATE=1 W=0.7 FSFE=1 WF=0.5 WE=1 \
  $PY -u -I analysis/path_audio.py build $DATA $A1_TEST $SPEED_TEST $W/pa/sub_v4e_pathaudio_ends.csv seen
cd $W/pa && md5sum *.csv && cd $W
echo "expected: $(grep -E 'oof_rows|ho_rows|ends' $M/MD5SUMS | tr '\n' ' ')"
echo "=== v4l anchors, both speed files ($(date '+%T'))"
mkdir -p anchors
for sp in test_speed audio_adapt_test_speed; do
  f=$R/preds/audio_speed/test_speed.npz; [ $sp = audio_adapt_test_speed ] && f=$R/preds/audio_adapt/test_speed.npz
  [ -f anchors/rows_v4l_$sp.csv ] || { OVERLAP=$OVERLAP_DETECT REL=0.02 SB=3 PATH_ANCHOR=0 OMP_NUM_THREADS=16 \
    $PY -u -I repo/src/anchor_seen.py $R/data $THUMBS $V4L $f anchors test
    mv anchors/seen_anchor_rows.csv anchors/rows_v4l_$sp.csv; }
done
SP=$($PY -I - $V4M anchors <<'PYEOF'
import sys, pandas as pd
m = pd.read_csv(sys.argv[1]).set_index("clip_id")
cols = ["fraction_start", "fraction_end"]
best = None
for sp in ("test_speed", "audio_adapt_test_speed"):
    r = pd.read_csv(f"{sys.argv[2]}/rows_v4l_{sp}.csv").set_index("clip_id")
    ov = pd.read_csv("preds/end_stack/overlap_detect.csv").set_index("clip_id").score
    r = r[ov.reindex(r.index).fillna(0) < 0.995]
    d = (r[cols] - m.loc[r.index, cols]).abs().to_numpy()
    print(f"{sp}: {len(r)} rows, |d| vs v4m max {d.max():.2e} median {pd.Series(d.ravel()).median():.2e}", file=sys.stderr)
    if best is None or d.max() < best[0]:
        best = (d.max(), sp)
print(best[1])
PYEOF
)
echo "anchor speed: $SP"; echo $SP > $W/anchor_speed.txt
echo "done part 1 $(date '+%T')"
