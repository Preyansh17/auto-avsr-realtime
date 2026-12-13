#!/bin/bash
# PLAN 7.30 MIX: synthetic share ladder on base B (T0 real + 296 trall rows x1). Derived from a26/bp/bp_submit.sh (BigPurple).
# Arms B_D10/B_D20/B_D50/B_D70 = B_D30_1k2 flags with only SHARE changed. NOT launched until Preyansh gives the go-ahead.
# usage (BigPurple login node): bash mix_submit.sh
set -euo pipefail
SV=/gpfs/scratch/pa2753/synvid; A=$SV/a25; B=$SV/a26/bp; L=$SV/a29/launch_log_mix.txt; mkdir -p $SV/a29 $B/logs
X=$A/man/x1200_v7.jsonl; XJ=$A/man/trall.jsonl
[ "$(md5sum < $SV/a24x/code/usr2_ft_d.py | cut -c1-8)" = 75723d84 ] && [ "$(md5sum < $SV/a24x/code/s3d_video.py | cut -c1-8)" = d4752cc8 ] \
  || { echo "a24x trainer copies differ from Torch patch_md5"; exit 2; }
[ -s $X ] && [ -s $XJ ] || { echo "missing manifests"; exit 2; }
echo "$(date) mix_submit start" >> $L
for spec in "B_D10 0.10" "B_D20 0.20" "B_D50 0.50" "B_D70 0.70"; do
  read -r arm sh <<< "$spec"; deps=""
  for s in 1 3 7 42; do
    j=$(sbatch --parsable -t 3:00:00 -J a29_${arm}_s$s \
        --export=ALL,ARM=$arm,SEED=$s,TRAINER=d,LR=2e-5,UPDATES=1000,WARMUP=100,EVAL_EVERY=100,SHARE=$sh,SYN=$X,SYN_END=0,FREEZE=none,PHOTO=on,XJ=$XJ $B/bp_t.sbatch)
    deps="$deps:$j"; echo "$arm s$s job $j" | tee -a $L
  done
  j=$(sbatch --parsable -J a29_${arm}_soup -d afterok$deps --kill-on-invalid-dep=yes --export=ALL,ARM=$arm,NAME=soup,SEEDS="1 3 7 42",ALPHAS="0.75" $B/bp_soup.sbatch)
  echo "$arm soup $j" | tee -a $L
done
