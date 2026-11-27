#!/bin/bash
#SBATCH --job-name=a24_s3_judge
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/pa2753/synvid/a24/logs/%x_%j.out
# A24 S3(b): judge (USR 2.0 Huge, beam 40, CTC 0.1, as the G5 gate) + G4 score on LTX zero-shot clips retimed to real pace.
set -euo pipefail
SV=/scratch/pa2753/synvid; PY=$SV/envs/usr2/bin/python; G=$SV/a24/s3/retime/g5
export PYTHONNOUSERSITE=1
(cd $SV/code/usr2 && $PY $SV/code/judge.py --rows $G/a/rows.jsonl --ckpt $SV/models/usr2/vsr_huge_hr.pth --backbone huge --out $G/a/judge.jsonl)
(cd $SV/t2m2/code && T2M2_G4=$G $PY g4.py score)
cat $G/g4_report.md
