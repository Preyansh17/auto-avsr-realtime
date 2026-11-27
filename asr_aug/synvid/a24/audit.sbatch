#!/bin/bash
#SBATCH --job-name=a24_audit
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48GB
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/pa2753/synvid/a24/logs/%x_%j.out
# A24 S1 + S2 (PLAN.md 7.3): stage-by-stage pipeline audit + recording-device audit. CPU only, devcrop env (cv2, av).
set -euo pipefail
SV=/scratch/pa2753/synvid
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8
$SV/envs/devcrop/bin/python $SV/a24/code/audit.py
