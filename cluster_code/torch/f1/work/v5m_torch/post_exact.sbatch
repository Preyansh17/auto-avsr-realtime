#!/bin/bash
#SBATCH -J f1b_v5mpx
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 0:30:00
#SBATCH -o /scratch/pa2753/f1/work/v5m_torch/logs/postx_%x_%j.out
# proof: post.sh on the base stacker output with v5m'"'"'s own anchor rows -> must give md5 02abf6e6...
set -euo pipefail
W=/scratch/pa2753/f1/work/v5m_torch
ANCHOR_ROWS=/scratch/pa2753/f1/repo_b/output/a1_mlpe/v5m_anchor_rows_v5l.csv bash $W/post.sh $W/stack/sub_v4h2_3align.csv $W/out_exactanchor
md5sum $W/out_exactanchor/sub_v5m.csv
