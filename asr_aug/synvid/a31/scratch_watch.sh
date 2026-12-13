#!/bin/bash
# Watch Torch /scratch/pa2753 quota (myquota on the login node) every 15 min; exit with an ALERT line when space% or files% >= $TH (95).
# Exits 0 only on alert, so the session that runs it in the background is woken to notify the user. Log: a31/scratch_watch.log.
S=$HOME/.ssh/sockets/pa2753@login.torch.hpc.nyu.edu-22; TH=${TH:-95}; LOG=$(dirname "$0")/scratch_watch.log
while true; do
  line=$(ssh -o BatchMode=yes -o ConnectTimeout=20 -S $S torch 'timeout 60 myquota 2>/dev/null' 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' | grep '^/scratch')
  if [ -n "$line" ]; then
    sp=$(echo "$line" | grep -oE '[0-9.]+TB\([0-9.]+%\)' | head -1); fi_=$(echo "$line" | grep -oE '/[0-9]+\([0-9.]+%\)' | head -1)
    ps=$(echo "$sp" | grep -oE '\([0-9.]+' | tr -d '('); pf=$(echo "$fi_" | grep -oE '\([0-9.]+' | tr -d '(')
    echo "$(date '+%F %T') space $sp files ${fi_#/}" >> "$LOG"
    if awk -v a="$ps" -v b="$pf" -v t="$TH" 'BEGIN{exit !((a+0)>=t || (b+0)>=t)}'; then
      echo "ALERT $(date '+%F %T') Torch /scratch at space $sp, files ${fi_#/} (threshold $TH%)" | tee -a "$LOG"; exit 0
    fi
  else echo "$(date '+%F %T') quota read failed (Torch socket down?)" >> "$LOG"; fi
  sleep 900
done
