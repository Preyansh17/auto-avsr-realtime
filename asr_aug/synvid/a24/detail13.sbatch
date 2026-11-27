#!/bin/bash
#SBATCH --job-name=a24_detail13_judge
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1:30:00
#SBATCH --output=/scratch/pa2753/synvid/a24/logs/%x_%j.out
# A24 7.13 P2: judge (USR 2.0 Huge, as the G5 gate) the detail-test conditions written by detail13.py prep, then report.
set -euo pipefail
SV=/scratch/pa2753/synvid; PY=$SV/envs/usr2/bin/python; O=$SV/a24/detail13
export PYTHONNOUSERSITE=1
for c in real_blurC4 real_blur045 c4_s1_sharp c4_s3_sharp c4_s5_sharp; do
  [ -s $O/$c/a/judge.jsonl ] && [ $(wc -l < $O/$c/a/judge.jsonl) -ge $(wc -l < $O/$c/a/rows.jsonl) ] && continue
  (cd $SV/code/usr2 && $PY $SV/code/judge.py --rows $O/$c/a/rows.jsonl --ckpt $SV/models/usr2/vsr_huge_hr.pth --backbone huge --out $O/$c/a/judge.jsonl)
done
$PY $SV/a24/code/detail13.py report
