#!/bin/bash
#SBATCH --job-name=a20_gen
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/pa2753/synvid/a20/logs/%x_%j.out
#SBATCH --open-mode=append
# A20: sample the generic generated clips S with gen.pth (seed 1), then build the RS extra-train manifest.
set -eo pipefail
SV=/scratch/pa2753/synvid; O=$SV/a20; PY=$SV/envs/usr2/bin/python
export PYTHONNOUSERSITE=1; cd $SV/t2m2/code
[ -f $O/S/rows.jsonl ] || $PY gen.py sample --items $O/S/items.jsonl --out $O/S --seed 1
$PY $O/code/a20_manifest.py
echo a20 gen done
