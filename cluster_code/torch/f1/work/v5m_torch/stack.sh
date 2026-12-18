#!/bin/bash
# stack.sh [out_csv]   end_stack (oof + holdout + test) on the v5m base, exactly the v5m settings (rebuild_v4e_v4j.sh step_end_stack).
# Extra env is passed through (anything end_stack.py reads, e.g. SIFT=..., SPAN_MODE=..., OOF_OUT=<per-clip OOF csv>, ALIGN=<other align dirs>,
# ALIGN_KS, NOISE_TR); to REPLACE a default set it in the environment (ALIGN, ITER, LR, LEAF, ...: defaults below are only used when unset).
# PATH_TARGET_DT defaults to 0.02 here: v5m was built before the path-timing fix (end_stack default is now 0); 0.02 reproduces v5m byte for byte.
# Rows: pa/{oof_rows_v4e,ho_rows_v4e,sub_v4e_pathaudio_ends}.csv (path_audio RATE=1 on the fused A1) unless OOF_ROWS/HO_ROWS/TEST_ROWS are set.
# Writes out_csv (default $W/stack/sub_v4h2_3align.csv) and a log next to it. Run it inside a Slurm job (16 cpu, 64 GB, ~6 min), e.g.
#   bash /scratch/pa2753/f1/repo_b/hpc/race_submit.sh cpu $W/stack.sh <out_csv>      (the script has no #SBATCH lines; add them with a wrapper)
#SBATCH -J f1b_v5mst
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 1:00:00
set -euo pipefail
source /scratch/pa2753/f1/work/v5m_torch/env.sh
OUTCSV=${1:-$W/stack/sub_v4h2_3align.csv}; mkdir -p "$(dirname "$OUTCSV")"
ALIGN=${ALIGN:-$ALIGN_ROOT/align_seg2full:$ALIGN_ROOT/align_seg1full:$ALIGN_ROOT/align_seg4full}   # ORDER: seg2 (al_), seg1 (al1_), seg4 (al2_)
cd $REPO
env -u NOISE_TR -u NOISE -u ALIGN_KS -u RATE ${NOISE_TR:+NOISE_TR=$NOISE_TR} ${NOISE:+NOISE=$NOISE} ${ALIGN_KS:+ALIGN_KS=$ALIGN_KS} \
  OMP_NUM_THREADS=16 ITER=${ITER:-600} LR=${LR:-0.03} LEAF=${LEAF:-63} AUD=${AUD:-0} FIT=${FIT:-1} PATH_STACK=${PATH_STACK:-1} BEST_A=${BEST_A:-1.0} A=${A_STACK:-1.0} ALIGN="$ALIGN" PATH_TARGET_DT=${PATH_TARGET_DT:-0.02} \
  $PY -u -I analysis/end_stack.py $DATA ${OOF_ROWS:-$W/pa/oof_rows_v4e.csv} $SPEED_FOLDS ${HO_ROWS:-$W/pa/ho_rows_v4e.csv} $SPEED_TEST \
  ${TEST_ROWS:-$W/pa/sub_v4e_pathaudio_ends.csv} "$OUTCSV" 2>&1 | tee "${OUTCSV%.csv}.log"
md5sum "$OUTCSV"
