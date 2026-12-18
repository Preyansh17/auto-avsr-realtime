#!/bin/bash
#SBATCH --job-name=prosody_eval
#SBATCH --account=torch_pr_39_general
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/pa2753/tts_eval/logs/%x_%j.out
#SBATCH --error=/scratch/pa2753/tts_eval/logs/%x_%j.out

set -euo pipefail

# nemo_asr, not whisper_asr: whisper_asr's numba/llvmlite segfaults inside librosa.pyin
# on the Xeon Platinum 8592+ compute nodes. It runs fine on the login node, so the crash
# only shows up under sbatch.
PY=/scratch/pa2753/envs/nemo_asr/bin/python
EVAL_DIR=/scratch/pa2753/tts_eval
RUNS=/scratch/th3482/TORGO/runs

mkdir -p "$EVAL_DIR/logs" "$EVAL_DIR/out"
cd "$EVAL_DIR"

# Paired analysis: the one run whose TTS prompts are the patient's own sentences,
# so every synthetic utterance has a real counterpart with identical text.
"$PY" prosody_metrics.py \
    --pairs pairs_patient_base.json \
    --out-dir out/patient_base \
    --title "patient_pipeline (patient transcripts, single longest reference)" \
    --workers 16

# Distribution-only analysis for the paper-style runs. Their prompts come from
# LibriSpeech, so there is no per-sentence pairing, but the marginal distributions
# of pace, pitch and rhythm are still directly comparable.
for RUN in \
    patient_higgs_whisper_paperstyle_20260702_080650 \
    patient_higgs_whisper_paperstyle_stitch5_20260709_074502 \
    patient_higgs_whisper_paperstyle_stitch10_20260709_074502 \
    patient_higgs_whisper_signature_shortprompts_20260702_133536
do
    echo "=================== $RUN"
    "$PY" prosody_metrics.py \
        --real-manifest "$RUNS/$RUN/manifests/real_manifest.csv" \
        --synth-metadata "$RUNS/$RUN/synthetic/metadata/*.csv" \
        --out-dir "out/$RUN" \
        --title "$RUN" \
        --workers 16
done

echo "DONE"
