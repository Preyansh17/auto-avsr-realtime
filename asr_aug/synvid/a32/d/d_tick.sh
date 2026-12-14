#!/bin/bash
# PLAN 8.4 phase D tick (Torch login node: sbatch / squeue / sacct / ls only). Run every ~10 min by d_loop.sh (Mac). Idempotent.
#  1 items (CPU): d_prep.py -> a32/d/gate (D70); s5_items.py endsil, GUIDE_STRENGTH=0.3 -> a32/d/gate_es03
#  2 S8d: s8d_render.sbatch (CPU; exits non-zero on the 8.4.3 data check -> train killed, STOP) -> s8d_train.sbatch (GPU,
#    preemptible, resumes from its checkpoints; resubmitted on failure, max 3)
#  3 15 cells <arm>_s<seed>: c4d / v5d once items exist, s8d / s8dv / s8de once S8d step 2000 exists; each on the soonest
#    (account, constraint) by --test-only; failed / timed-out resubmitted (resume, h100|h200, max 3); PENDING >= 1 h moved when
#    another account / GPU type starts > 1 h sooner (8.3.8 rule, <= 3 per tick)
#  4 all 15 COMPLETED (70 seed-s clips and checks each) -> re-crop only:dph -> readout a32.sbatch dread (once rank_d.py exists)
# State: a32/d/jobs.txt ("<key> <jobid> <resubmits>"), log a32/d/launch_log.txt.
set -uo pipefail
source /scratch/pa2753/synvid/a32/code/pool/pool_common.sh   # SV A PRE RES TL CACC OPTS_ALL OPTS_H est pick
D=$SV/a32/d; DL=$D/launch_log.txt; J=$D/jobs.txt; X=$SV/a32/code; mkdir -p $D/gen $SV/a32/logs; touch $J
S8B=$A/s8/train_iphone/checkpoints/step_02000/weights.safetensors; S8D=$D/s8d/train/checkpoints/step_02000/weights.safetensors
jid() { awk -v k=$1 '$1==k {print $2}' $J | tail -1; }
nre() { awk -v k=$1 '$1==k {print $3}' $J | tail -1; }
rec() { echo "$1 $2 $3" >> $J; }
st() { sacct -n -X -j $1 -o State 2>/dev/null | head -1 | awk '{print $1}'; }
log() { echo "$(date +%F_%T) $*" | tee -a $DL; }
BAD="FAILED|NODE_FAIL|TIMEOUT|OUT_OF_ME|BOOT_FAIL|DEADLINE"  # not PREEMPTED: --requeue brings the same job id back (c4d_s1 duplicate 2026-12-14)

# 1 items
if [ ! -s $D/gate_es03/items.jsonl ] && [ -z "$(jid items)" ]; then
  j=$(sbatch --parsable --account=$CACC --partition=cs --job-name=a32d_items --cpus-per-task=4 --mem=16G --time=1:30:00 \
      --output=$SV/a32/logs/%x_%j.out --wrap="set -e; export PYTHONNOUSERSITE=1; $SV/envs/usr2/bin/python $X/d/d_prep.py 70; \
      GUIDE_STRENGTH=0.3 $SV/envs/usr2/bin/python $A/code/s5_items.py $D/gate endsil $D/gate_es03")
  rec items $j 0; log "items $j"
fi
# 2 S8d data -> training
if [ ! -f $S8D ] && [ -z "$(jid render)" ]; then
  r=$(sbatch --parsable --account=$CACC --partition=cs $X/d/s8d_render.sbatch)
  read acc con bt <<<"$(pick "$OPTS_ALL")"
  t=$(sbatch --parsable --dependency=afterok:$r --kill-on-invalid-dep=yes $(af $acc) --constraint="$con" --requeue $X/d/s8d_train.sbatch)
  rec render $r 0; rec train $t 0; log "S8d render $r (CPU); train $t afterok ($acc, $con, est $bt)"
fi
r=$(jid render); [ -n "$r" ] && [[ "$(st $r)" =~ ^($BAD|CANCELLED) ]] && [ -z "$(jid render_stop)" ] && { rec render_stop $r 0; log "S8d render $r $(st $r): data check / render failed -> STOP (8.4.3); see a32/logs/a32_s8d_render_$r.out"; }
t=$(jid train)
if [ -n "$t" ] && [ ! -f $S8D ] && [[ "$(st $t)" =~ ^($BAD) ]] && [ "$(nre train)" -lt 3 ]; then
  read acc con bt <<<"$(pick "$OPTS_H")"; n=$(sbatch --parsable $(af $acc) --constraint="$con" --requeue --time=6:00:00 $X/d/s8d_train.sbatch)
  rec train $n $(( $(nre train) + 1 )); log "S8d train $t $(st $t) -> resubmit $n ($acc, $con, est $bt; resumes)"
fi
# 3 cells
subcell() {  # arm seed account constraint -> job id
  local arm=$1 s=$2 acc=$3 con=$4 it=$D/gate lora=$S8B dur=""
  case $arm in v5d) dur="1 10" ;; s8d) lora=$S8D ;; s8dv) lora=$S8D; dur="1 10" ;; s8de) lora=$S8D; it=$D/gate_es03 ;; esac
  env A21_ITEMS=$it A21_G=$D/gen/${arm}_s$s SEED=$s NOSCORE=1 PIPE=one "A21_PROMPT_PREFIX=semg3person " ${dur:+"A21_AUTO_DUR=$dur"} \
      "LTX_EXTRA=--lora $lora 1.0" sbatch --parsable --job-name=a32d_${arm}_s$s $(af $acc) --constraint="$con" --requeue \
      --time=$TL --output=$SV/a32/logs/%x_%j.out --export=ALL $A/code/gate.sbatch
}
done_n=0; moves=0; tnow=$(date +%s); summ=""
for arm in c4d v5d s8d s8dv s8de; do for s in 1 3 5; do
  k=${arm}_s$s; j=$(jid $k)
  if [ -z "$j" ]; then
    [ -s $D/gate/items.jsonl ] && [ -s $D/gate_es03/items.jsonl ] || continue
    [[ $arm == s8d* ]] && [ ! -f $S8D ] && continue
    read acc con bt <<<"$(pick "$OPTS_ALL")"; j=$(subcell $arm $s $acc "$con"); rec $k $j 0; log "cell $k $j ($acc, $con, est $bt)"; continue
  fi
  s0=$(st $j); summ="$summ $k:${s0:-?}"
  if [[ "$s0" =~ ^($BAD) ]] && [ "$(nre $k)" -lt 3 ]; then
    read acc con bt <<<"$(pick "$OPTS_H")"; n=$(subcell $arm $s $acc "$con"); rec $k $n $(( $(nre $k) + 1 ))
    log "cell $k $j $s0 on $(sacct -n -X -j $j -o NodeList | head -1 | tr -d ' ') -> resubmit $n ($acc, $con, est $bt)"
  elif [ "$s0" = COMPLETED ]; then
    g=$D/gen/$k; n1=$(ls $g/raw 2>/dev/null | grep -c "_s$s.mp4$"); nc=$(grep -c "\"seed\": $s[,}]" $g/check.jsonl 2>/dev/null || echo 0)
    if [ "$n1" -ge 70 ] && [ "$nc" -ge 70 ]; then done_n=$((done_n+1)); else log "cell $k COMPLETED but s$s raw $n1 / checks $nc"; fi
  elif [ "$s0" = PENDING ] && [ $moves -lt 3 ]; then
    read ja jf jv <<<"$(squeue -h -j $j -o "%a %f %V")"; [ -n "${jv:-}" ] || continue
    [ $((tnow - $(date -d "$jv" +%s))) -lt 3600 ] && continue
    S0=$(squeue -h -j $j --start -o "%S"); read acc con bt <<<"$(pick "$OPTS_ALL")"
    [ "$bt" = 9999 ] || { [ "${acc#np:}" = "$ja" ] && [ "$con" = "$jf" ]; } && continue
    eb=$(date -d "$bt" +%s 2>/dev/null || echo 0); ej=$(date -d "$S0" +%s 2>/dev/null || echo 0)
    if [ "$ej" = 0 ] || [ $((ej - eb)) -gt 3600 ]; then
      n=$(subcell $arm $s $acc "$con")
      if [ "$(squeue -h -j $j -o %T)" = PENDING ]; then scancel $j; rec $k $n $(nre $k); moves=$((moves+1)); log "rebalance $k $j (est ${S0:-N/A}) -> $n ($acc, $con, est $bt)"
      else scancel $n; fi
    fi
  fi
done; done
echo "$(date +%T) phase D cells complete $done_n/15;$summ"
# 4 re-crop + readout
if [ $done_n -eq 15 ] && [ -z "$(jid recrop)" ]; then
  cd $X; rc=$(sbatch --parsable --account=$CACC --partition=cs --job-name=a32d_recrop --cpus-per-task=16 --mem=48G --time=3:00:00 a32.sbatch recrop only:dph)
  rec recrop $rc 0; log "all 15 cells complete; recrop only:dph $rc"
fi
rc=$(jid recrop)
if [ -n "$rc" ] && [ -z "$(jid read)" ] && [ -f $X/d/rank_d.py ]; then
  cd $X; q=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:$rc --account=$CACC --partition=cs --job-name=a32d_read --cpus-per-task=8 --mem=64G --time=4:00:00 a32.sbatch dread)
  rec read $q 0; log "readout $q (afterok $rc)"
fi
q=$(jid read); [ -n "$q" ] && echo "phase D readout $q: $(st $q)"
