#!/bin/bash
# PLAN 8.3.6 tick (run every ~10 min from the Mac). gen_ids.txt rows "F<f> c<k> <jobid> <resubmits>". A chunk whose job ended
# FAILED / NODE_FAIL / TIMEOUT / OUT_OF_MEMORY / BOOT_FAIL is resubmitted (resumes; h100|h200 only, max 3). When all 24 are COMPLETED
# with 100 seed-1 clips and 100 seed-1 checks, submits 24 manifests -> 2 merges -> recrop -> pool check (once; chain_ids.txt).
set -uo pipefail; source $(dirname $0)/pool_common.sh
NT=$((2 * POOL_NCH)); done_n=0; : > $ST.new; summ=""
while read F c j r; do
  s=$(sacct -n -X -j $j -o State 2>/dev/null | head -1 | awk '{print $1}'); s=${s:-UNKNOWN}; f=${F#F}
  case $s in
    FAILED|NODE_FAIL|TIMEOUT|OUT_OF_ME*|BOOT_FAIL|DEADLINE)
      if [ $r -lt 3 ]; then node=$(sacct -n -X -j $j -o NodeList | head -1 | tr -d ' '); read acc con bt <<<"$(pick "$OPTS_H")"
        n=$(subgen $f $c $acc "$con"); echo "$(date +%F_%T) $F $c $j $s on $node -> resubmit $n ($acc, $con, est $bt)" | tee -a $L; j=$n; r=$((r+1)); s=RESUB
      fi;;
    COMPLETED)
      g=$X/gen_${F}_$c; n1=$(ls $g/raw | grep -c "_s1.mp4$"); nc=$(grep -c '"seed": 1' $g/check.jsonl 2>/dev/null || echo 0)
      if [ "$n1" -ge 100 ] && [ "$nc" -ge 100 ]; then done_n=$((done_n+1)); else echo "$F $c COMPLETED but s1 $n1 / check $nc"; s=INCOMPLETE; fi;;
  esac
  echo "$F $c $j $r" >> $ST.new; summ="$summ $s"
done < $ST
mv $ST.new $ST
# rebalance (PLAN 8.3.6, Preyansh 2026-12-14 "keep checking ... shift the jobs"): a PENDING chunk whose own start estimate is N/A or
# > 1 h later than the soonest (account, constraint) option moves there (new job first, old cancelled only if still pending); <= 4 per tick
moves=0; tnow=$(date +%s)
while read F c j r; do
  [ $moves -ge 4 ] && break
  read st S0 <<<"$(squeue -h -j $j --start -o "%T %S" 2>/dev/null)"; [ "${st:-}" = PENDING ] || continue
  read ja jf jv <<<"$(squeue -h -j $j -o "%a %f %V")"; [ $((tnow - $(date -d "$jv" +%s))) -lt 3600 ] && continue  # waited >= 1 h
  read acc con bt <<<"$(pick "$OPTS_ALL")"; [ "$bt" = 9999 ] && continue
  [ "${acc#np:}" = "$ja" ] && [ "$con" = "$jf" ] && continue  # same account and GPU type: moving only resets queue age
  eb=$(date -d "$bt" +%s 2>/dev/null || echo 0); ej=$(date -d "$S0" +%s 2>/dev/null || echo 0)
  if [ "$ej" = 0 ] || [ $((ej - eb)) -gt 3600 ]; then
    f=${F#F}; n=$(subgen $f $c $acc "$con")
    if [ "$(squeue -h -j $j -o %T 2>/dev/null)" = PENDING ]; then scancel $j; sed -i "s/^$F $c $j /$F $c $n /" $ST
      echo "$(date +%F_%T) rebalance $F $c $j (est ${S0:-N/A}) -> $n ($acc, $con, est $bt)" | tee -a $L; moves=$((moves+1))
    else scancel $n; fi
  fi
done < <(cat $ST)
echo "$(date +%T) chunks complete $done_n/$NT; states:$(echo $summ | tr ' ' '\n' | sort | uniq -c | tr '\n' ' ')"
if [ $done_n -eq $NT ] && [ ! -s $CH ]; then
  KD="--kill-on-invalid-dep=yes"; merges=""
  for f in 1 2; do mans=""
    for k in $(seq 0 $((POOL_NCH - 1))); do c=$(printf c%02d $k)
      m=$(sbatch --parsable --job-name=a32p_man_F${f}_$c --account=$CACC --partition=cs --cpus-per-task=2 --mem=8G --time=0:20:00 \
          --output=$SV/a32/logs/%x_%j.out --wrap="export PYTHONNOUSERSITE=1 A21_ITEMS=$X/items_F${f}_$c; $SV/envs/usr2/bin/python $SV/a21/code/a21_post.py $X/gen_F${f}_$c train xg_v5h${f}_$c")
      mans="$mans:$m"; done
    mg=$(sbatch --parsable $KD --dependency=afterok$mans --job-name=a32p_merge_F$f --account=$CACC --partition=cs --cpus-per-task=1 --mem=4G \
         --time=0:10:00 --output=$SV/a32/logs/%x_%j.out --wrap="$SV/envs/usr2/bin/python $SV/a32/code/pool/pool_merge.py $f"); merges="$merges:$mg"
    echo "F$f mans$mans merge $mg" >> $CH; done
  cd $SV/a32/code
  rc=$(sbatch --parsable $KD --dependency=afterok$merges --account=$CACC --partition=cs --job-name=a32p_recrop --cpus-per-task=16 --mem=48G --time=3:00:00 a32.sbatch recrop only:v5p)
  q=$(sbatch --parsable $KD --dependency=afterok:$rc --account=$CACC --partition=cs --job-name=a32p_check --cpus-per-task=8 --mem=64G --time=4:00:00 a32.sbatch poolcheck)
  echo "recrop $rc check $q" >> $CH; echo "$(date +%F_%T) all $NT chunks complete; chain: $(tr '\n' ' ' < $CH)" | tee -a $L
fi
[ -s $CH ] && { q=$(awk '/^recrop/ {print $4}' $CH); echo "chain check $q: $(sacct -n -X -j $q -o State | head -1)"; }
