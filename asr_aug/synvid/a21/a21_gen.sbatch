#!/bin/bash
#SBATCH --job-name=a21_gen
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/pa2753/synvid/a21/logs/%x_%j.out
#SBATCH --open-mode=append
# A21: sample S100 and P with the A16 generator (gen.pth, seed 1), then write the extra-train manifests. Resumable per set.
set -eo pipefail
SV=/scratch/pa2753/synvid; O=$SV/a21; PY=$SV/envs/usr2/bin/python
export PYTHONNOUSERSITE=1; cd $SV/t2m2/code
nvidia-smi --query-gpu=name --format=csv,noheader
[ -f $O/S100/rows.jsonl ] || $PY gen.py sample --items $O/S100/items.jsonl --out $O/S100 --seed 1
$PY $O/code/a21_manifest.py $O/S100 $O/man/G0s.jsonl gen_g0
[ -f $O/P/rows.jsonl ] || $PY gen.py sample --items $O/P/items.jsonl --out $O/P --seed 1
$PY $O/code/a21_manifest.py $O/P $O/man/P.jsonl gen_g0
echo a21 gen done
