#!/bin/bash
P=/scratch/pa2753/envs/nemo_asr/bin/python
echo host $(hostname)
s=$(date +%s)
$P prosody_metrics_v2.py --real-manifest /scratch/th3482/TORGO/runs/patient_higgs_whisper_20260702_072656/manifests/real_manifest.csv --synth-metadata "/scratch/th3482/TORGO/runs/patient_higgs_whisper_20260702_072656/synthetic/metadata/*.csv" --references-csv /scratch/th3482/TORGO/runs/patient_higgs_whisper_20260702_072656/manifests/references.csv --out-dir out/smoke_v2 --limit 200 --workers 16 --executor process
echo "exit $? seconds $(($(date +%s)-s))"
