#!/bin/bash
#SBATCH -J f1b_fx_abn_pipe
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 1:30:00
#SBATCH -o /scratch/pa2753/f1/logs/f1b_fx_abn_pipe_%j.out
# usage: pipe.sbatch ctrl|cand   (ctrl = preds/audio_speed/test_speed.npz, cand = mixed_test_speed.npz)
set -euo pipefail
R=/scratch/pa2753/f1; PY=$R/env/bin/python; K=$R/work/lb_fix/abn
CASE=${1:?ctrl|cand}
if [ "$CASE" = ctrl ]; then SP=$R/preds/audio_speed/test_speed.npz; else SP=$K/mixed_test_speed.npz; fi
D=$K/$CASE; mkdir -p $D/anchor; cp -n $R/work/anchor_v4l/anchors_test.npz $D/anchor/
export OMP_NUM_THREADS=16
cd $R/repo
echo "== step1 path_audio build ($CASE, speed $SP) $(date)"
env -u MAXDEV -u SAVE -u ROWS_OUT RATE=1 FSFE=1 WF=0.5 W=0.7 WE=1 $PY -u -I analysis/path_audio.py build ../data ../preds/sub/sub_v4c_drive_refine.csv $SP $D/sub_pa.csv seen
echo "== step2 end_stack $(date)"
env -u NOISE_TR -u NOISE -u ALIGN_KS -u RATE ITER=600 LR=0.03 LEAF=63 AUD=0 FIT=1 PATH_STACK=1 BEST_A=1.0 ALIGN=../preds/align_seg2full:../preds/align_seg1full:../preds/align_seg4full A=1.0 \
  $PY -u -I analysis/end_stack.py ../data ../preds/end_stack/oof_rows_v4r.csv ../preds/audio_speed/speed_folds.npz ../preds/end_stack/ho_rows_v4r1.csv $SP $D/sub_pa.csv $D/sub_3align.csv
cd $R
echo "== step3 assemble + seam $(date)"
$PY -I repo/analysis/build_sub_seen_unseen.py $D/sub_3align.csv preds/unseen_stack/unseen_ft_lagc_a05.csv $D/sub_raw.csv
$PY -I repo/analysis/seam_fix.py $D/sub_raw.csv $D/sub_seam.csv
echo "== step4 anchors $(date)"
cd $R/repo
REUSE=1 REL=0.02 SB=3 PATH_ANCHOR=0 OVERLAP=$R/preds/end_stack/overlap_detect.csv $PY -u -I src/anchor_seen.py $R/data $R/work/thumbs_u8 $D/sub_seam.csv $R/preds/audio_adapt/test_speed.npz $D/anchor test
cd $R
$PY -I repo/analysis/merge_anchor_rows.py $D/sub_seam.csv $D/anchor/seen_anchor_rows.csv $D/sub_m_raw.csv
$PY -I repo/analysis/seam_fix.py $D/sub_m_raw.csv $D/sub_final.csv
md5sum $D/sub_final.csv preds/sub/sub_v4m_anchor.csv
echo "== done $(date)"
