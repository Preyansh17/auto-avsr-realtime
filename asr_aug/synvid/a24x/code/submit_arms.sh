#!/bin/bash
# PLAN 7.24a step (2): submit the screen arms in 12 lanes (<= 12 concurrent trainings, disk gate) after the gate job.
# Lanes 0-7 start after the 8 reference trainings (afterany), lanes 8-11 right after the gate; every arm job needs afterok:GATE.
# Soups afterok on their 4 seeds. Job ids appended to a24x/launch_log.txt. usage: submit_arms.sh GATE_JOBID REF_JOBIDS(8, comma)
set -eo pipefail
cd /scratch/pa2753/synvid/a24x/code; LOG=/scratch/pa2753/synvid/a24x/launch_log.txt
GATE=${1:?}; IFS=, read -ra REF <<< "${2:?}"; [ ${#REF[@]} = 8 ] || { echo "need 8 ref ids"; exit 2; }
X=/scratch/pa2753/synvid/a25/man/x1200_v7.jsonl
P="--comment=preemption=yes;requeue=true --constraint=a100|h100|h200"
ACC=(torch_pr_39_general torch_pr_60_general torch_pr_39_tandon_advanced torch_pr_60_tandon_advanced)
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
T
)
ITEMS=()
while read -r arm tr lr up wu ev sh syn se fz ph tm seeds; do
  [ -z "$arm" ] && continue; [ "$syn" = X ] && syn=$X
  for s in ${seeds//,/ }; do ITEMS+=("$arm|$tr|$lr|$up|$wu|$ev|$sh|$syn|$se|$fz|$ph|$tm|$s"); done
done <<< "$ARMS"
echo "$(date) submit_arms: ${#ITEMS[@]} trainings, gate $GATE, refs ${2}" >> $LOG
declare -A LAST; declare -A SEEDJOBS
for i in "${!ITEMS[@]}"; do
  IFS='|' read -r arm tr lr up wu ev sh syn se fz ph tm s <<< "${ITEMS[$i]}"; lane=$((i % 12))
  dep="afterok:$GATE"
  if [ -n "${LAST[$lane]}" ]; then dep="$dep,afterany:${LAST[$lane]}"; elif [ $lane -lt 8 ]; then dep="$dep,afterany:${REF[$lane]}"; fi
  j=$(sbatch --parsable -A ${ACC[$((i % 4))]} $P -t $tm -d $dep -J a24x_${arm}_s$s \
      --export=ALL,ARM=$arm,SEED=$s,TRAINER=$tr,LR=$lr,UPDATES=$up,WARMUP=$wu,EVAL_EVERY=$ev,SHARE=$sh,SYN=$syn,SYN_END=$se,FREEZE=$fz,PHOTO=$ph t.sbatch)
  LAST[$lane]=$j; SEEDJOBS[$arm]="${SEEDJOBS[$arm]}:$j"; echo "$arm s$s lane $lane job $j dep $dep" | tee -a $LOG
done
soup() { local arm=$1 name=$2 seeds=$3 alphas=$4 deps=$5
  j=$(sbatch --parsable -A torch_pr_39_general $P -d afterok$deps -J a24x_${arm}_$name --export=ALL,ARM=$arm,NAME=$name,SEEDS="$seeds",ALPHAS="$alphas" soup.sbatch)
  echo "$arm $name soup job $j" | tee -a $LOG; }
for arm in T0_nophoto D30_fzE D30_fz D30_tail T0_2k1 D30_1k2_3k; do soup $arm soup "1 3 7 42" "0.75" "${SEEDJOBS[$arm]}"; done
for arm in T0_lr1 T0_lr4 D30_lr1 D30_lr4; do soup $arm soup "1 3 7 42" "0.75 1.0" "${SEEDJOBS[$arm]}"; done
# T0_3k: two soups; the seed job ids are in submission order 1,3,7,42,2,4,5,6
IFS=: read -ra J3 <<< "${SEEDJOBS[T0_3k]#:}"
soup T0_3k soup "1 3 7 42" "0.75" ":${J3[0]}:${J3[1]}:${J3[2]}:${J3[3]}"
soup T0_3k soupR2 "2 4 5 6" "0.75" ":${J3[4]}:${J3[5]}:${J3[6]}:${J3[7]}"
