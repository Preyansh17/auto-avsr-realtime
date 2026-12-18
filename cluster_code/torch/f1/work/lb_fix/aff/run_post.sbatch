#!/bin/bash
#SBATCH -J f1b_fx_aff_run
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 1:00:00
#SBATCH -o /scratch/pa2753/f1/logs/f1b_fx_aff_%j.out
# usage: run.sbatch ctrl|aff     seen pipeline of v4m (steps 1-4), ctrl = unchanged speeds, aff = affine-corrected test-only speeds
set -euo pipefail
V=${1:?ctrl|aff}
R=/scratch/pa2753/f1
W=$R/work/lb_fix/aff/$V
PY=$R/env/bin/python
mkdir -p $W/anchor
if [ "$V" = ctrl ]; then SPD=$R/preds/audio_speed/test_speed.npz; else SPD=$R/work/lb_fix/aff/test_speed_aff.npz; fi
echo "variant $V speed $SPD $(date)"
if [ "${SKIP12:-0}" != 1 ]; then
cd $R/repo
echo "=== step 1 path_audio build"
env -u MAXDEV -u SAVE -u ROWS_OUT OMP_NUM_THREADS=16 RATE=1 FSFE=1 WF=0.5 W=0.7 WE=1 \
  $PY -u -I analysis/path_audio.py build ../data ../preds/sub/sub_v4c_drive_refine.csv $SPD $W/sub_pa.csv seen
echo "=== step 2 end_stack"
env -u NOISE_TR -u NOISE -u ALIGN_KS -u RATE OMP_NUM_THREADS=16 ITER=600 LR=0.03 LEAF=63 AUD=0 FIT=1 PATH_STACK=1 BEST_A=1.0 A=1.0 \
  ALIGN=$R/preds/align_seg2full:$R/preds/align_seg1full:$R/preds/align_seg4full \
  $PY -u -I analysis/end_stack.py ../data ../preds/end_stack/oof_rows_v4r.csv ../preds/audio_speed/speed_folds.npz \
  ../preds/end_stack/ho_rows_v4r1.csv $SPD $W/sub_pa.csv $W/sub_stack.csv
fi
cd $R
echo "=== step 3 assemble + seam"
$PY -I repo/analysis/build_sub_seen_unseen.py $W/sub_stack.csv preds/unseen_stack/unseen_ft_lagc_a05.csv $W/sub_raw.csv 2>&1 | grep -v Warning
$PY -I repo/analysis/seam_fix.py $W/sub_raw.csv $W/sub_seam.csv
echo "=== step 4 anchors"
cp work/anchor_v4l/anchors_test.npz $W/anchor/anchors_test.npz
env OMP_NUM_THREADS=16 OVERLAP=preds/end_stack/overlap_detect.csv REUSE=1 REL=0.02 SB=3 PATH_ANCHOR=0 MODE=test \
  $PY -u -I repo/src/anchor_seen.py data work/thumbs_u8 $W/sub_seam.csv preds/audio_adapt/test_speed.npz $W/anchor test
$PY -I repo/analysis/merge_anchor_rows.py $W/sub_seam.csv $W/anchor/seen_anchor_rows.csv $W/sub_merged.csv
$PY -I repo/analysis/seam_fix.py $W/sub_merged.csv $W/sub_final.csv
md5sum $W/sub_final.csv
echo "done $V $(date)"
