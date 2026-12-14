#!/bin/bash
# PLAN 7.26 base B (with 7.26a amendments): B0 readout now (TRall fp32 chain vs T0 ref); BR2 = TRallR2 (byte copy of
# trall.jsonl) seeds 2/4/5/6; BX4 = TRallx4 (the 296 trall rows x4, the weight T0 gives t_real_all) seeds 1/3/7/42 (TRall's
# seeds); each via a25_t.sbatch, soup via a23_soupx (NAME=soup), then its readout (TAG=br / x4). test57 rule asserted first.
# --requeue on every preemptible job (Torch JobRequeue=0: without it a preempted job is cancelled, not requeued).
# Usage: ACCT=<account> bash b_submit.sh
set -euo pipefail
SV=/scratch/pa2753/synvid; A=$SV/a25; X=$SV/a26/code; ACCT=${ACCT:?}; L=$SV/a26/launch_log.txt; mkdir -p $SV/a26/logs
PRE=(--account=$ACCT --requeue --comment="preemption=yes;requeue=true" --constraint="a100|h100|h200")
[ -f $A/man/TRallR2.jsonl ] || cp $A/man/trall.jsonl $A/man/TRallR2.jsonl
cmp $A/man/trall.jsonl $A/man/TRallR2.jsonl
[ -f $A/man/TRallx4.jsonl ] || cat $A/man/trall.jsonl $A/man/trall.jsonl $A/man/trall.jsonl $A/man/trall.jsonl > $A/man/TRallx4.jsonl
[ "$(grep -c . $A/man/TRallx4.jsonl)" -eq $((4 * $(grep -c . $A/man/trall.jsonl))) ] || { echo "TRallx4 row count"; exit 2; }
for m in TRallR2 TRallx4; do python3 $X/b_check.py $A/man/$m.jsonl | sed "s/^/$m /" | tee -a $L; done
b0=$(TAG=b0 sbatch --parsable "${PRE[@]}" --export=ALL $X/b_read.sbatch); echo "a26 B0 readout $b0 $ACCT $(date +%F)" >> $L
arm() {  # arm name, seeds, readout tag
  local ARM=$1 SEEDS=$2 TAG=$3 ids=() id s sp br
  for s in $SEEDS; do
    id=$(ARM=$ARM SEED=$s sbatch --parsable "${PRE[@]}" --job-name=a26_${ARM}_s$s --output=$SV/a26/logs/%x_%j.out --export=ALL $A/code/a25_t.sbatch)
    ids+=($id); echo "a26 $ARM seed$s $id $ACCT $(date +%F)" >> $L
  done
  sp=$(ARM=$ARM SEEDS="$SEEDS" NAME=soup sbatch --parsable "${PRE[@]}" --job-name=a26_${ARM}_soup \
       --dependency=afterok:$(IFS=:; echo "${ids[*]}") --kill-on-invalid-dep=yes --export=ALL $SV/a23/code/a23_soupx.sbatch)
  echo "a26 $ARM soup $sp $ACCT $(date +%F)" >> $L
  br=$(TAG=$TAG sbatch --parsable "${PRE[@]}" --job-name=a26_bread_$TAG --dependency=afterok:$sp --kill-on-invalid-dep=yes --export=ALL $X/b_read.sbatch)
  echo "a26 $ARM readout ($TAG) $br $ACCT $(date +%F)" >> $L
  echo "$ARM: train ${ids[*]}; soup $sp; read $br"
}
echo "B0 $b0"; arm TRallR2 "2 4 5 6" br; arm TRallx4 "1 3 7 42" x4
