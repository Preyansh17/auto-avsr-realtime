#!/bin/bash
# PLAN 7.29 replication: only if a29/read/a29_read_a29_r1.json has verdict.LODO_screen_pass true. LODO folds, seeds 2/4/5/6, soupR2,
# then readout TAG=a29_r2 (assembles L_soup, L_soupR2, R_soup). env ACC.
set -euo pipefail
SV=/scratch/pa2753/synvid; W=$SV/a29; L=$W/launch_log.txt; ACC=${ACC:?}
PRE="--comment=preemption=yes;requeue=true"; KD="--kill-on-invalid-dep=yes"; G='--constraint=a100|h100|h200'
python3 -c "import json,sys; v=json.load(open('$W/read/a29_read_a29_r1.json'))['verdict']; sys.exit(0 if v.get('LODO_screen_pass') else 1)" \
  || { echo "no screen pass: no replication"; exit 1; }
soups=""
for k in 0 1 2 3 4 5 6; do ARM=L$k; deps=""
  for s in 2 4 5 6; do j=$(sbatch --parsable -A $ACC "$PRE" "$G" -J a29_${ARM}_s$s --export=ALL,ARM=$ARM,FOLD=$ARM,SEED=$s $W/code/a29_t.sbatch); deps="$deps:$j"; done
  q=$(sbatch --parsable -A $ACC "$PRE" "$G" $KD -d afterok$deps -J a29_${ARM}_soupR2 --export=ALL,ARM=$ARM,SEEDS="2 4 5 6",NAME=soupR2 $W/code/a29_soup.sbatch)
  echo "$ARM R2 seeds${deps//:/ } soupR2 $q" | tee -a $L; soups="$soups:$q"
done
r=$(TAG=a29_r2 sbatch --parsable -A $ACC "$PRE" "$G" $KD -d afterok$soups --export=ALL $W/code/a29_read.sbatch); echo "readout a29_r2 $r $(date)" | tee -a $L
