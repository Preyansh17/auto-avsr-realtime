#!/bin/bash
#SBATCH --job-name=a24_conf_real
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/pa2753/synvid/a24/logs/%x_%j.out
# A24 7.12: real reference for conf40 (real MacBook crops -> mp4 + rows, judged by USR 2.0 as in G4).
set -euo pipefail
SV=/scratch/pa2753/synvid; PY=$SV/envs/usr2/bin/python; G4=$SV/a24/conf/g4
export PYTHONNOUSERSITE=1 T2M2_G4=$G4
[ -e $G4/apnet.pth ] || ln -s $SV/t2m2/g4/apnet.pth $G4/apnet.pth
(cd $SV/t2m2/code && $PY g4.py realref)
(cd $SV/code/usr2 && $PY $SV/code/judge.py --rows $G4/real_a/rows.jsonl --ckpt $SV/models/usr2/vsr_huge_hr.pth --backbone huge --out $G4/real_a/judge.jsonl)
