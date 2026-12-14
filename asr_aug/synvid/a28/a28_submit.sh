#!/bin/bash
# PLAN 7.28 launcher (Torch login node, sbatch only): prep (CPU) -> 5 decodes (F1 from his delivered checkpoint, read-only; the four
# 7.24a T0 soups from their ingredients) -> readout (two chain runs + a28_read.py). All decodes on ONE GPU type (h200) so the
# fp16 fusion / beam numerics are comparable between F1 and the soups. env ACC (GPU), CACC (CPU). Ids -> a28/launch_log.txt.
set -euo pipefail
SV=/scratch/pa2753/synvid; A=$SV/a25/runs; L=$SV/a28/launch_log.txt; mkdir -p $SV/a28/logs
ACC=${ACC:?}; CACC=${CACC:?}; PRE="--comment=preemption=yes;requeue=true"; KD="--kill-on-invalid-dep=yes"
F1=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105/model/semg3_usr2_F1_a075_20261027.pth
for S in $A/T0t/soup $A/T0t/soupR2 $A/T0tR3/soup $A/T0tR4/soup; do for f in $(cat $S/ingredients.txt); do
  [ -s $f ] || { echo "missing ingredient $f"; exit 2; }; done; done; [ -s $F1 ] || { echo "missing $F1"; exit 2; }
p=$(sbatch --parsable --account=$CACC $SV/a28/code/a28_prep.sbatch); echo "$(date) a28 prep $p ($CACC)" | tee -a $L
deps=""
sub() { local n=$1; shift
  j=$(sbatch --parsable -A $ACC "$PRE" --constraint=h200 $KD --time=5:00:00 -d afterok:$p -J a28_dec_$n --export=ALL,NAME=$n,"$@" $SV/a28/code/a28_dec.sbatch)
  echo "decode $n $j" | tee -a $L; deps="$deps:$j"; }
sub F1 CK=$F1
sub T0t SOUP=$A/T0t/soup; sub T0tR2 SOUP=$A/T0t/soupR2; sub T0tR3 SOUP=$A/T0tR3/soup; sub T0tR4 SOUP=$A/T0tR4/soup
r=$(TAG=fus_main sbatch --parsable -A $ACC "$PRE" --constraint="a100|h100|h200" $KD -d afterok$deps --export=ALL $SV/a28/code/a28_read.sbatch)
echo "readout fus_main $r ($ACC) $(date)" | tee -a $L
