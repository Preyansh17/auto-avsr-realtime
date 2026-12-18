#!/bin/bash
#SBATCH -J f1b_fx_w_all
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 1:30:00
#SBATCH -o /scratch/pa2753/f1/logs/f1b_fx_w_%j.out
# key w: control (= v4m rebuild) + candidate (half-weight path_audio rows on only==1 clips) + holdout/OOF cost of the halving
set -euo pipefail
R=/scratch/pa2753/f1
D=$R/work/lb_fix/w
PY=$R/env/bin/python
mkdir -p $D
export OMP_NUM_THREADS=16
cleanenv() { env -u RATE -u MAXDEV -u WE -u SAVE -u ROWS_OUT -u NOISE_TR -u NOISE -u ALIGN_KS -u FSFE -u WF -u W "$@"; }
SPD=../preds/audio_speed/test_speed.npz

# ---- step 1: path_audio build (control W=0.7 WF=0.5; half W=0.35 WF=0.25)
cd $R/repo
cleanenv RATE=1 FSFE=1 WF=0.5 W=0.7 WE=1 $PY -u -I analysis/path_audio.py build ../data ../preds/sub/sub_v4c_drive_refine.csv $SPD $D/c_pa.csv seen
cleanenv RATE=1 FSFE=1 WF=0.25 W=0.35 WE=1 $PY -u -I analysis/path_audio.py build ../data ../preds/sub/sub_v4c_drive_refine.csv $SPD $D/h_pa.csv seen

# merged rows: text-level, half-weight lines for only==1 clips, control lines otherwise
$PY -I - $D/c_pa.csv $D/h_pa.csv $R/work/audio_adapt/labels.csv $D/m_pa.csv <<'PYEOF'
import sys, csv
c, h, lab, out = sys.argv[1:5]
only = {r["clip_id"] for r in csv.DictReader(open(lab)) if r["only"] == "1"}
lc, lh = open(c).read().splitlines(), open(h).read().splitlines()
assert len(lc) == len(lh) and lc[0] == lh[0]
n = 0; res = [lc[0]]
for a, b in zip(lc[1:], lh[1:]):
    assert a.split(",")[0] == b.split(",")[0]
    if a.split(",")[0] in only:
        res.append(b); n += (a != b)
    else:
        res.append(a)
open(out, "w").write("\n".join(res) + "\n")
print("only==1 clips", len(only), "of which rows differing between W=0.7 and W=0.35:", n)
PYEOF

# ---- step 2: end stacker (unchanged), test rows = step-1 output
for K in c m; do
  cleanenv OMP_NUM_THREADS=16 ITER=600 LR=0.03 LEAF=63 AUD=0 FIT=1 PATH_STACK=1 BEST_A=1.0 \
     ALIGN=../preds/align_seg2full:../preds/align_seg1full:../preds/align_seg4full A=1.0 \
     $PY -u -I analysis/end_stack.py ../data ../preds/end_stack/oof_rows_v4r.csv ../preds/audio_speed/speed_folds.npz \
     ../preds/end_stack/ho_rows_v4r1.csv ../preds/audio_speed/test_speed.npz $D/${K}_pa.csv $D/${K}_3align.csv
done

# ---- step 3: assemble (seen + 638 exact reset to v4c + unseen) and seam fix
cd $R
for K in c m; do
  $PY work/f1b_build2.py $D/${K}_3align.csv preds/unseen_stack/unseen_ft_lagc_a05.csv $D/${K}_assem.csv
  $PY repo/analysis/seam_fix.py $D/${K}_assem.csv $D/${K}_seam.csv
done
md5sum $D/c_seam.csv preds/sub/sub_v4l_seam.csv

# ---- step 4: partial anchors (reuse the v4l anchors), merge, seam fix again
for K in c m; do
  mkdir -p $D/${K}_anchor; cp -n work/anchor_v4l/anchors_test.npz $D/${K}_anchor/
  (cd repo && OVERLAP=$R/preds/end_stack/overlap_detect.csv REUSE=1 REL=0.02 SB=3 PATH_ANCHOR=0 \
     $PY -u -I src/anchor_seen.py $R/data $R/work/thumbs_u8 $D/${K}_seam.csv $R/preds/audio_adapt/test_speed.npz $D/${K}_anchor test)
  $PY repo/analysis/merge_anchor_rows.py $D/${K}_seam.csv $D/${K}_anchor/seen_anchor_rows.csv $D/${K}_merged.csv
  $PY repo/analysis/seam_fix.py $D/${K}_merged.csv $D/${K}_final.csv
done
md5sum $D/c_final.csv preds/sub/sub_v4m_anchor.csv
cp $D/m_final.csv $D/sub_v4n_w.csv
md5sum $D/sub_v4n_w.csv

# ---- holdout / OOF cost of halving the audio weight (RATE=1)
cd $R/repo
for P in "0.7 0.5" "0.35 0.25"; do set -- $P
  echo "== holdout RATE=1 W=$1 WF=$2"
  cleanenv RATE=1 FSFE=1 WF=$2 W=$1 $PY -u -I analysis/path_audio.py holdout ../data ../bundle/v3_bundle/a1_v3_refine2/holdout.parquet ../preds/audio_speed/test_speed.npz
done
for P in "0.7 0.5" "0.35 0.25"; do set -- $P
  echo "== oof RATE=1 W=$1 WF=$2"
  cleanenv RATE=1 FSFE=1 WF=$2 W=$1 $PY -u -I analysis/path_audio.py oof ../data ../bundle/a1_oof_predictions_v2.csv ../preds/audio_speed/speed_folds.npz ../repo/splits/folds.csv || true
done
echo ALLDONE
