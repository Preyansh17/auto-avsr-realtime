#!/bin/bash
#SBATCH -J f1b_v5mal
#SBATCH -c 16
#SBATCH --mem=40G
#SBATCH -t 3:00:00
#SBATCH --array=0-59
#SBATCH -o /scratch/pa2753/f1/work/v5m_torch/logs/align_%x_%A_%a.out
# frame_align on the fused A1 (v5m inputs). env: SEG (2|1|4), QPTS (unset or 1), OUTD (output dir). QSTEP=2.
# submit: SEG=2 OUTD=$W/align_seg2_mlpe bash repo_b/hpc/race_submit.sh cpu $W/align.sbatch
set -euo pipefail
R=/scratch/pa2753/f1; W=$R/work/v5m_torch; I=$W/inputs
SEEN=(2025_abu_dhabi 2025_australian 2025_austrian 2025_azerbaijan 2025_bahrain 2025_belgian 2025_british 2025_canadian
      2025_chinese 2025_emilia-romagna 2025_hungarian 2025_italian 2025_japanese 2025_las_vegas 2025_mexico_city 2025_monaco
      2025_qatar 2025_singapore 2025_spanish 2025_united_states)
id=${SLURM_ARRAY_TASK_ID}; T=${SEEN[$((id / 3))]}
nt=${SLURM_CPUS_PER_TASK:-16}
[ -s "$OUTD/align_${T}_$((id % 3)).csv" ] && { echo "exists, skip"; exit 0; }
cd $R/repo_b
if [ -n "${QPTS:-}" ]; then export QPTS; else unset QPTS; fi
env -u SHAPE OMP_NUM_THREADS=$nt OPENBLAS_NUM_THREADS=$nt MKL_NUM_THREADS=$nt \
  SEG=$SEG QSTEP=2 OOF_CSV=$I/a1_oof.csv HO_PARQUET=$I/a1_holdout.parquet TEST_CSV=$I/a1_test.csv \
  SPEED_OOF=$R/preds/audio_speed/speed_folds.npz SPEED_TEST=$R/preds/audio_speed/test_speed.npz \
  $R/env/bin/python -u -I src/frame_align.py $R/data $R/work/thumbs_u8 $OUTD $T $((id % 3)) 3
