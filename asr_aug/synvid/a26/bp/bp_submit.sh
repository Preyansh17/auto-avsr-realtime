#!/bin/bash
# PLAN 7.26b on BigPurple (Preyansh: "Yes, run all 48"; "if torch has a lot of jobs use bigpurple"):
#  (1) B reference TRallR2 (seeds 2/4/5/6) and BX4 TRallx4 (seeds 1/3/7/42) with the TRall recipe (a25/code/a25_t.sbatch,
#      md5-identical to Torch), soups NAME=soup alpha 0.75 (bp_soup.sbatch);
#  (2) B-port: the 48 trainings of a24x/code/submit_arms.sh as B_<arm> (same flags + XJ = a25/man/trall.jsonl) plus
#      B_D30_1k2 (the 2e-5 synthetic arm on B, 4 trainings), soups as 7.24a (R arms alphas 0.75 + 1.0; B_T0_3k soup + soupR2).
# Inputs are checked first (every npz of every role and manifest present under the Torch mirror). No in-home data is moved:
# the a25 roles (incl. a20_home) were mirrored for the 7.18 stock T0 runs. Job ids -> a26/bp/launch_log_bp.txt.
# usage (BigPurple login node): bash bp_submit.sh
set -euo pipefail
SV=/gpfs/scratch/pa2753/synvid; A=$SV/a25; B=$SV/a26/bp; L=$B/launch_log_bp.txt; mkdir -p $B/logs
X=$A/man/x1200_v7.jsonl; XJ=$A/man/trall.jsonl
$SV/envs/usr2/bin/python - <<PYX
import json, os, glob
M = "$SV/mirror/scratch/"; rm = lambda p: M + p[len("/scratch/"):] if p.startswith("/scratch/") else p
fs = glob.glob("$A/split/roles/*.jsonl") + ["$X", "$XJ", "$A/man/TRallR2.jsonl", "$A/man/TRallx4.jsonl"]
bad = {f: sum(not os.path.exists(rm(json.loads(l)["video_path"])) for l in open(f) if l.strip()) for f in fs}
print({os.path.basename(k): v for k, v in bad.items()}); assert not any(bad.values()), "missing npz"
PYX
cmp $A/man/trall.jsonl $A/man/TRallR2.jsonl
[ "$(grep -c . $A/man/TRallx4.jsonl)" -eq 1184 ]
[ "$(md5sum < $SV/a24x/code/usr2_ft_v1.py | cut -c1-8)" = 989bd498 ] && [ "$(md5sum < $SV/a24x/code/usr2_ft_d.py | cut -c1-8)" = 75723d84 ] \
  && [ "$(md5sum < $SV/a24x/code/s3d_video.py | cut -c1-8)" = d4752cc8 ] || { echo "a24x trainer copies differ from Torch patch_md5"; exit 2; }
echo "$(date) bp_submit start" >> $L
soup() {  # arm name seeds alphas deps
  local j; j=$(sbatch --parsable -J a26bp_${1}_$2 -d afterok$5 --kill-on-invalid-dep=yes --export=ALL,ARM=$1,NAME=$2,SEEDS="$3",ALPHAS="$4" $B/bp_soup.sbatch)
  echo "$1 $2 soup $j" | tee -a $L; }
for spec in "TRallR2|2 4 5 6" "TRallx4|1 3 7 42"; do
  IFS='|' read -r arm seeds <<< "$spec"; deps=""
  for s in $seeds; do
    j=$(sbatch --parsable -p a100_short --requeue -J a26bp_${arm}_s$s --output=$B/logs/%x_%j.out --export=ALL,ARM=$arm,SEED=$s $A/code/a25_t.sbatch)
    deps="$deps:$j"; echo "$arm s$s job $j" | tee -a $L
  done
  soup $arm soup "$seeds" "0.75" "$deps"
done
#      arm          trainer lr    updates warm eval share syn syn_end freeze photo time    seeds
ARMS=$(cat <<'T'
T0_nophoto   v1 2e-5 1000 100 100 0    none 0   none off  3:00:00 1,3,7,42
T0_lr1       v1 1e-5 1000 100 100 0    none 0   none on   3:00:00 1,3,7,42
T0_lr4       v1 4e-5 1000 100 100 0    none 0   none on   3:00:00 1,3,7,42
D30_lr1      d  1e-5 1000 100 100 0.30 X    0   none on   3:00:00 1,3,7,42
D30_lr4      d  4e-5 1000 100 100 0.30 X    0   none on   3:00:00 1,3,7,42
D30_fzE      d  2e-5 1000 100 100 0.30 X    0   enc  on   3:00:00 1,3,7,42
D30_fz       d  2e-5 1000 100 100 0.30 X    0   fe   on   3:00:00 1,3,7,42
D30_tail     d  2e-5 1000 100 100 0.30 X    600 none on   3:00:00 1,3,7,42
T0_2k1       v1 2e-5 2100 100 100 0    none 0   none on   4:30:00 1,3,7,42
T0_3k        v1 2e-5 3000 100 100 0    none 0   none on   6:00:00 1,3,7,42,2,4,5,6
D30_1k2_3k   d  2e-5 3000 100 100 0.30 X    0   none on   6:00:00 1,3,7,42
D30_1k2      d  2e-5 1000 100 100 0.30 X    0   none on   3:00:00 1,3,7,42
T
)
declare -A SEEDJOBS; n=0
while read -r arm tr lr up wu ev sh syn se fz ph tm seeds; do
  [ -z "$arm" ] && continue; [ "$syn" = X ] && syn=$X
  for s in ${seeds//,/ }; do
    j=$(sbatch --parsable -t $tm -J a26bp_B_${arm}_s$s \
        --export=ALL,ARM=B_$arm,SEED=$s,TRAINER=$tr,LR=$lr,UPDATES=$up,WARMUP=$wu,EVAL_EVERY=$ev,SHARE=$sh,SYN=$syn,SYN_END=$se,FREEZE=$fz,PHOTO=$ph,XJ=$XJ $B/bp_t.sbatch)
    SEEDJOBS[$arm]="${SEEDJOBS[$arm]:-}:$j"; n=$((n + 1)); echo "B_$arm s$s job $j" | tee -a $L
  done
done <<< "$ARMS"
for arm in T0_nophoto D30_fzE D30_fz D30_tail T0_2k1 D30_1k2_3k D30_1k2; do soup B_$arm soup "1 3 7 42" "0.75" "${SEEDJOBS[$arm]}"; done
for arm in T0_lr1 T0_lr4 D30_lr1 D30_lr4; do soup B_$arm soup "1 3 7 42" "0.75 1.0" "${SEEDJOBS[$arm]}"; done
IFS=: read -ra J3 <<< "${SEEDJOBS[T0_3k]#:}"
soup B_T0_3k soup "1 3 7 42" "0.75" ":${J3[0]}:${J3[1]}:${J3[2]}:${J3[3]}"
soup B_T0_3k soupR2 "2 4 5 6" "0.75" ":${J3[4]}:${J3[5]}:${J3[6]}:${J3[7]}"
echo "$(date) bp_submit done: 8 reference/BX4 + $n B-port trainings" | tee -a $L
