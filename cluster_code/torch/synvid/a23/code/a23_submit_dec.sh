#!/bin/bash
# Torch side (run via ssh): verify the copied soup md5, then submit stock / tta / bn x3 / fill x2 decodes, all pinned to a100.
set -euo pipefail
SV=/scratch/pa2753/synvid; A23=$SV/a23; cd $A23
m=$(md5sum t0soup/wise_a0.75.pth.part | cut -d" " -f1); [ "$m" = 3bf266244892e3a3e30d1d26b838aa24 ] || { echo "md5 mismatch $m"; exit 2; }
mv t0soup/wise_a0.75.pth.part t0soup/wise_a0.75.pth
ACC="--account=torch_pr_39_tandon_advanced"; PRE="--comment=preemption=yes;requeue=true"; C="--constraint=a100"
s=$(sbatch --parsable $ACC "$PRE" $C -J a23_soup code/a23_soup.sbatch < /dev/null); echo "a23_soup(stock) $s"
t=$(sbatch --parsable $ACC "$PRE" $C -J a23_tta code/a23_tta.sbatch < /dev/null); echo "a23_tta $t"
for B in causal sameday perclip; do b=$(sbatch --parsable $ACC "$PRE" $C -J a23_bn_$B --export=ALL,BN=$B code/a23_bn.sbatch < /dev/null); echo "a23_bn_$B $b"; done
for F in rep gray; do f=$(sbatch --parsable $ACC "$PRE" $C -J a23_fill_$F --export=ALL,FILL=$F code/a23_rdec.sbatch < /dev/null); echo "a23_fill_$F $f"; done
