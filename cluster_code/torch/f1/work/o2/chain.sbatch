#!/bin/bash
#SBATCH -J f1o2_chain
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 1:50:00
#SBATCH -o /scratch/pa2753/f1/work/o2/logs/chain_%j.out
# O2 = v5n recipe on the lap-vote A1: end_stack SPAN_MODE=2 + SIFT (PATH_TARGET_DT=0.02) -> telemetry shape w=1 (oof/ho/test)
# -> paired eval vs v5n -> post.sh with v5m anchor rows pinned. exact_xy_copy is applied locally afterwards.
set -euo pipefail
L=/scratch/pa2753/f1/work/o2/.chain_lock; if ! mkdir $L 2>/dev/null; then h=$(cat $L/job 2>/dev/null); squeue -h -j "$h" 2>/dev/null | grep -q . && { echo "chain held by $h"; exit 0; }; fi; echo $SLURM_JOB_ID > $L/job
source /scratch/pa2753/f1/work/o2/env.sh
N=$W/stack; mkdir -p $N
export SPAN_MODE=2 SIFT=$R/work/sift_ends:$R/work/sift_ends_v5m
X=$R/work/addons2; V=$R/work/addons/span2_sift
cd $X/repo_x
OOF_OUT=$N/oof.csv HO_OUT=$N/ho.csv OMP_NUM_THREADS=16 ITER=600 LR=0.03 LEAF=63 AUD=0 FIT=1 PATH_STACK=1 BEST_A=1.0 A=1.0 \
  ALIGN=$ALIGN_ROOT/align_seg2full:$ALIGN_ROOT/align_seg1full:$ALIGN_ROOT/align_seg4full PATH_TARGET_DT=0.02 \
  $PY -u -I analysis/end_stack.py $DATA $W/pa/oof_rows_v4e.csv $SPEED_FOLDS $W/pa/ho_rows_v4e.csv $SPEED_TEST $W/pa/sub_v4e_pathaudio_ends.csv $N/stack.csv > $N/stack.log 2>&1
grep -E "ends\+path|holdout|folds" $N/stack.log | grep -v Warning | tail -8
for k in oof ho test; do
  case $k in oof) IN=oof.csv; OUT=oof_s.csv;; ho) IN=ho.csv; OUT=ho_s.csv;; test) IN=stack.csv; OUT=stack_s.csv;; esac
  env -u RATE OMP_NUM_THREADS=1 THREADS=16 APPLY_IN=$N/$IN APPLY_OUT=$N/$OUT APPLY_W=1.0 APPLY_KIND=$k $PY -u -I analysis/path_shape_tel.py $DATA - > /dev/null
done
for S in oof ho; do
  echo "=== eval $S vs v5n"
  $PY -u -I analysis/addon_eval.py $DATA $S $W/eval v5n=$V/${S}_shape_w1.0.csv o2=$N/${S}_s.csv 2>&1 | grep -v Warning
done
ANCHOR_ROWS=$R/repo_b/output/a1_mlpe/v5m_anchor_rows_v5l.csv bash $W/post.sh $N/stack_s.csv $W/out
echo "chain done $(date)"
