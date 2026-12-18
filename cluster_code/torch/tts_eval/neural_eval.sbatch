#!/bin/bash
#SBATCH --job-name=neural_eval
#SBATCH --account=torch_pr_39_general
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/pa2753/tts_eval/logs/%x_%j.out
#SBATCH --error=/scratch/pa2753/tts_eval/logs/%x_%j.out

set -euo pipefail

# nemo_asr, not whisper_asr: HuBERT-large ships only pytorch_model.bin, and
# transformers refuses torch.load below torch 2.6 (CVE-2025-32434). whisper_asr is
# pinned at torch 2.5.1; nemo_asr is on 2.12.1.
PY=/scratch/pa2753/envs/nemo_asr/bin/python
EVAL_DIR=/scratch/pa2753/tts_eval
RUNS=/scratch/th3482/TORGO/runs
BASE_RUN=patient_higgs_whisper_20260702_072656

# Compute nodes have no outbound network; models were pre-fetched on the login node.
export HF_HOME=/scratch/pa2753/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mkdir -p "$EVAL_DIR/logs" "$EVAL_DIR/out"
cd "$EVAL_DIR"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# The pairs file carries no reference prompt, so pull it out of the run manifest;
# without it SIM-o against the voice Higgs was actually conditioned on is skipped.
REF_WAV=$("$PY" -c "
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
print(rows[0]['audio_path'] if rows else '')
" "$RUNS/$BASE_RUN/manifests/references.csv")
echo "reference prompt: $REF_WAV"

"$PY" neural_metrics.py \
    --pairs pairs_patient_base.json \
    --reference-audio "$REF_WAV" \
    --out-dir out/patient_base \
    --title "patient_pipeline (patient transcripts, single longest reference)"

for RUN in \
    patient_higgs_whisper_paperstyle_20260702_080650 \
    patient_higgs_whisper_paperstyle_stitch5_20260709_074502 \
    patient_higgs_whisper_paperstyle_stitch10_20260709_074502
do
    echo "=================== $RUN"
    "$PY" neural_metrics.py \
        --real-manifest "$RUNS/$RUN/manifests/real_manifest.csv" \
        --synth-metadata "$RUNS/$RUN/synthetic/metadata/*.csv" \
        --out-dir "out/$RUN" \
        --title "$RUN" \
        --limit 400
done

echo "DONE"
