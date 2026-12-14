#!/bin/bash
# PLAN 8.3.6 (2026-12-14): cancel the pending man / merge / recrop / check chain (pool_tick.sh submits it once all 24 chunks are done),
# then move every PENDING generation chunk to the soonest (account, constraint) option; RUNNING chunks stay. Writes gen_ids.txt.
set -uo pipefail; source $(dirname $0)/pool_common.sh
for j in $(squeue -u pa2753 -h -o "%i %j" | awk '$2 ~ /^a32p_(man|merge|recrop|check)/ {print $1}'); do scancel $j; done
echo "$(date +%F_%T) pending man / merge / recrop / check chain cancelled (pool_tick.sh submits it after all 24 chunks complete)" | tee -a $L
: > $ST.new
for f in 1 2; do for k in $(seq 0 11); do c=$(printf c%02d $k)
  read o st <<<"$(squeue -u pa2753 -h -n a32p_g_F${f}_$c -o "%i %T" | head -1)"
  if [ "${st:-}" != PENDING ]; then echo "F$f $c ${o:-none} 0" >> $ST.new; echo "F$f $c ${o:-none} ${st:-gone}: kept"; continue; fi
  read acc con bt <<<"$(pick "$OPTS_ALL")"; j=$(subgen $f $c $acc "$con")
  if [ "$(squeue -h -j $o -o %T 2>/dev/null)" = PENDING ]; then scancel $o; echo "F$f $c $j 0" >> $ST.new
    echo "$(date +%F_%T) moved a32p_g_F${f}_$c $o -> $j ($acc, $con, est $bt)" | tee -a $L
  else scancel $j; echo "F$f $c $o 0" >> $ST.new; echo "F$f $c: $o started meanwhile, new $j cancelled" | tee -a $L; fi
done; done
mv $ST.new $ST; cat $ST
