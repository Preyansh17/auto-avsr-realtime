#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=10:00:00
# PLAN 7.31.8e: twin of a pending P5 gate job (same job name, other account). Whichever starts first wins:
# if the sibling is already RUNNING this twin exits 1 (its man job waits on afterok:A?afterok:B); else it cancels the pending sibling
# and runs the same resumable gate.sbatch with the same env.
set -uo pipefail
others=$(squeue -u pa2753 -h -n "$SLURM_JOB_NAME" -o "%i %T" | awk -v me="$SLURM_JOB_ID" '$1 != me')
if echo "$others" | grep -q RUNNING; then echo "sibling already running: $others"; exit 1; fi
for j in $(echo "$others" | awk '{print $1}'); do scancel "$j" && echo "cancelled pending sibling $j"; done
exec bash /scratch/pa2753/synvid/a24/code/gate.sbatch
