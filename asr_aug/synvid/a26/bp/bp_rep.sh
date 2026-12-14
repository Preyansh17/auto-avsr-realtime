#!/bin/bash
# PLAN 7.26b replication of a B-port screen pass (pre-registered: screen B_<arm> chain <= B-ref - 6 -> replication soup, seeds
# 2/4/5/6, BigPurple). Same flags as the arm's row in bp_submit.sh (copied below, unchanged), XJ = a25/man/trall.jsonl, soup
# NAME=soupR2 alpha 0.75 (bp_soup.sbatch). Readout: bport_read.sbatch adds B_<arm>R2 = a25/runs/B_<arm>/soupR2 (confirm rule).
# usage (BigPurple login node): bash bp_rep.sh <arm>   e.g. bash bp_rep.sh D30_tail
set -euo pipefail
SV=/gpfs/scratch/pa2753/synvid; A=$SV/a25; B=$SV/a26/bp; L=$B/launch_log_bp.txt
X=$A/man/x1200_v7.jsonl; XJ=$A/man/trall.jsonl; ARM=${1:?arm}
#      arm          trainer lr    updates warm eval share syn syn_end freeze photo time
ROW=$(grep "^$ARM " <<'T'
T0_nophoto   v1 2e-5 1000 100 100 0    none 0   none off  3:00:00
D30_fzE      d  2e-5 1000 100 100 0.30 X    0   enc  on   3:00:00
D30_fz       d  2e-5 1000 100 100 0.30 X    0   fe   on   3:00:00
D30_tail     d  2e-5 1000 100 100 0.30 X    600 none on   3:00:00
D30_1k2      d  2e-5 1000 100 100 0.30 X    0   none on   3:00:00
T
) || { echo "not a screen arm: $ARM"; exit 2; }
read -r arm tr lr up wu ev sh syn se fz ph tm <<< "$ROW"; [ "$syn" = X ] && syn=$X
[ -f $A/runs/B_$arm/soupR2/SOUP_DONE ] && { echo "B_$arm/soupR2 already done"; exit 2; }
[ "$(md5sum < $SV/a24x/code/usr2_ft_v1.py | cut -c1-8)" = 989bd498 ] && [ "$(md5sum < $SV/a24x/code/usr2_ft_d.py | cut -c1-8)" = 75723d84 ] \
  && [ "$(md5sum < $SV/a24x/code/s3d_video.py | cut -c1-8)" = d4752cc8 ] || { echo "a24x trainer copies differ from Torch patch_md5"; exit 2; }
echo "$(date) bp_rep $arm start" >> $L; deps=""
for s in 2 4 5 6; do
  [ -d $A/runs/B_$arm/seed$s ] && { echo "seed dir B_$arm/seed$s exists; refusing to overwrite"; exit 2; }
  j=$(sbatch --parsable -t $tm -J a26bp_B_${arm}_s$s \
      --export=ALL,ARM=B_$arm,SEED=$s,TRAINER=$tr,LR=$lr,UPDATES=$up,WARMUP=$wu,EVAL_EVERY=$ev,SHARE=$sh,SYN=$syn,SYN_END=$se,FREEZE=$fz,PHOTO=$ph,XJ=$XJ $B/bp_t.sbatch)
  deps="$deps:$j"; echo "B_$arm s$s job $j (replication)" | tee -a $L
done
j=$(sbatch --parsable -J a26bp_B_${arm}_soupR2 -d afterok$deps --kill-on-invalid-dep=yes \
    --export=ALL,ARM=B_$arm,NAME=soupR2,SEEDS="2 4 5 6",ALPHAS="0.75" $B/bp_soup.sbatch)
echo "B_$arm soupR2 soup $j (replication)" | tee -a $L
