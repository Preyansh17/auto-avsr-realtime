#!/bin/bash
export HF_HOME=/scratch/pa2753/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
s=$(date +%s)
/scratch/pa2753/envs/nemo_asr/bin/python neural_metrics_v2.py --real-manifest /scratch/th3482/TORGO/runs/patient_higgs_whisper_20260702_072656/manifests/real_manifest.csv --synth-metadata "/scratch/th3482/TORGO/runs/patient_higgs_whisper_20260702_072656/synthetic/metadata/*.csv" --references-csv /scratch/th3482/TORGO/runs/patient_higgs_whisper_20260702_072656/manifests/references.csv --out-dir out/smoke_nv2 --limit 60
echo "exit $? seconds $(($(date +%s)-s))"
