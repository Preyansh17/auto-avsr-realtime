#!/bin/bash
#SBATCH --job-name=a22_bJ
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3:00:00
#SBATCH --output=/scratch/pa2753/synvid/a22/logs/%x_%j.out
# PLAN 7.22 B: judge J (a22/runs/J/soup/wise_a0.75.pth) on every complete B70 run in a22/b/runs.tsv, same judge.py decode
# as the stock judge (beam 40, CTC 0.1). Resumable (judge.py skips judged take_ids). Then the collector.
set -eo pipefail
SV=/scratch/pa2753/synvid; PY=$SV/envs/usr2/bin/python; JK=$SV/a22/runs/J/soup/wise_a0.75.pth; O=$SV/a22/b; mkdir -p $O/J
export PYTHONNOUSERSITE=1
[ -f $JK ] || { echo "no judge J checkpoint"; exit 2; }
$PY $SV/a22/code/b22.py list
nvidia-smi --query-gpu=name --format=csv,noheader
while IFS=$'\t' read -r name st rec seed rows stock; do
  n=$(grep -c . $rows); have=$(cat $O/J/$name.jsonl 2>/dev/null | grep -c . || true)
  [ "$have" -ge "$n" ] && continue
  (cd $SV/code/usr2 && $PY $SV/code/judge.py --rows $rows --ckpt $JK --backbone huge --out $O/J/$name.jsonl)
done < $O/runs.tsv
$PY $SV/a22/code/b22.py collect
echo B22 DONE
