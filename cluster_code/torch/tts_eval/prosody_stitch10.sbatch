#!/bin/bash
#SBATCH --job-name=prosody_stitch10
#SBATCH --account=torch_pr_39_general
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --output=/scratch/pa2753/tts_eval/logs/%x_%j.out
#SBATCH --error=/scratch/pa2753/tts_eval/logs/%x_%j.out

set -euo pipefail

# whisper_asr segfaults in librosa.pyin on the Xeon Platinum 8592+ compute nodes.
PY=/scratch/pa2753/envs/nemo_asr/bin/python
RUNS=/scratch/th3482/TORGO/runs
RUN=patient_higgs_whisper_paperstyle_stitch10_20260709_074502

cd /scratch/pa2753/tts_eval

"$PY" prosody_metrics.py \
    --real-manifest "$RUNS/$RUN/manifests/real_manifest.csv" \
    --synth-metadata "$RUNS/$RUN/synthetic/metadata/*.csv" \
    --out-dir "out/$RUN" \
    --title "$RUN" \
    --workers 32

echo "DONE"
