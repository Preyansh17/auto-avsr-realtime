#!/bin/bash
#SBATCH -J f1b_v5mch
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 2:00:00
#SBATCH -o /scratch/pa2753/f1/work/v5m_torch/logs/chain_%x_%j.out
# v5m chain part 2: stack.sh (end_stack on the 3 new align dirs) then post.sh; compares with v5m.
set -euo pipefail
W=/scratch/pa2753/f1/work/v5m_torch; M=/scratch/pa2753/f1/repo_b/output/a1_mlpe
mkdir -p $W/stack
OOF_OUT=$W/stack/oof_perclip.csv bash $W/stack.sh $W/stack/sub_v4h2_3align.csv
echo "expected v4h2: $(grep v4h2 $M/MD5SUMS)"
bash $W/post.sh $W/stack/sub_v4h2_3align.csv $W/out_base
echo "expected: $(grep -E "v5l|v5m_sub|anchor_rows" $M/MD5SUMS | tr "\n" " ")"
md5sum $W/out_base/anchors/rows_v5l.csv $W/out_base/sub_v5l.csv $W/out_base/sub_v5m.csv
cp $W/out_base/sub_v5m.csv $W/sub_v5m_torch.csv
