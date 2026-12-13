#!/bin/bash
#SBATCH --job-name=a24x_l01
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --output=/scratch/pa2753/synvid/a24x/logs/%x_%j.out
# PLAN 7.24a L1 stats (ref.json, maps.json, l1_stats.json, coverage) then L0 (HW2 per-clip gain vs lighting / topic similarity).
# CPU only, counts / statistics only. usr2 env (torch for s3d_video._blur). MODE=stats|read (read = L1 outcomes, after the readout).
set -eo pipefail
SV=/scratch/pa2753/synvid; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
PY=$SV/envs/usr2/bin/python
if [ "${MODE:?}" = stats ]; then
  $PY $SV/a24x/code/l1.py stats
  $PY $SV/a24x/code/l0.py
else
  $PY $SV/a24x/code/l1.py read
fi
echo "a24x L $MODE done $(date)"
