#!/bin/bash
# PLAN 8.3.9 LV-400 BigPurple generation hedge relay (Mac, every 10 min; logic of a31/c2x/bp_relay.sh):
#  - copy finished BigPurple seed-1 raw clips (a32/pool/bpx/gen_F<f>_c<k>/raw/<sid>_s1.mp4) into Torch a32/pool/x/gen_F<f>_c<k>/raw,
#    never overwriting (tar --skip-old-files);
#  - a chunk whose Torch gate job is RUNNING has its PENDING BigPurple sub-chunk jobs cancelled (running ones finish; extra clips harmless);
#  - exits when no BigPurple a32p_bp job is left and every BigPurple clip is on Torch. Log a32/pool/bp_pool_relay.log.
S=$HOME/.ssh/sockets/pa2753@login.torch.hpc.nyu.edu-22; BX=/gpfs/scratch/pa2753/synvid/a32/pool/bpx; TX=/scratch/pa2753/synvid/a32/pool/x
LOG=$(dirname "$0")/bp_pool_relay.log
t() { ssh -o BatchMode=yes -o ControlPath=$S pa2753@login.torch.hpc.nyu.edu "$@" 2>/dev/null; }
b() { ssh -o BatchMode=yes -o ConnectTimeout=20 -o ControlMaster=auto -o ControlPath=$HOME/.ssh/sockets/bp-mux -o ControlPersist=60m bigpurple "$@" 2>/dev/null | grep -v -E "^Load|requirement"; }
CH="F1_c01 F1_c02 F1_c03 F2_c00 F2_c01 F2_c02 F2_c03"
while true; do
  if [ -z "$(t 'echo ok')" ]; then echo "$(date '+%F %T') TORCH SOCKET DOWN (Preyansh must re-login)" >> "$LOG"; sleep 600; continue; fi
  if [ -z "$(b 'echo ok')" ]; then echo "$(date '+%F %T') BIGPURPLE UNREACHABLE (VPN / Kerberos?)" >> "$LOG"; sleep 600; continue; fi
  bq=$(b 'squeue -u pa2753 -h -o "%j %T %i"' | grep a32p_bp_); tq=$(t 'squeue -u pa2753 -h -o "%j %T"'); left=0; summ=""
  for c in $CH; do
    bl=$(b "cd $BX/gen_$c/raw && ls | grep '_s1.mp4$'" | sort); tl=$(t "ls $TX/gen_$c/raw | grep '_s1.mp4$'" | sort)
    new=$(comm -23 <(echo "$bl" | grep .) <(echo "$tl" | grep .))
    if [ -n "$new" ]; then
      n=$(echo "$new" | wc -l | tr -d ' ')
      # raw ssh for the tar stream: b() filters stdout through grep, which mangles binary data (copy failures 03:13-05:43)
      echo "$new" | ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath=$HOME/.ssh/sockets/bp-mux bigpurple "cd $BX/gen_$c/raw && tar cf - -T -" 2>/dev/null \
        | t "cd $TX/gen_$c/raw && tar xf - --skip-old-files && echo ok" | grep -q ok \
        && echo "$(date '+%F %T') $c copied $n BP clips to Torch" >> "$LOG" || { echo "$(date '+%F %T') $c copy failed" >> "$LOG"; left=1; }
    fi
    if echo "$tq" | grep -q "^a32p_g_${c} RUNNING"; then
      for j in $(echo "$bq" | awk -v p="a32p_bp_${c}_q" 'index($1, p) == 1 && $2 == "PENDING" {print $3}'); do
        b "scancel $j"; echo "$(date '+%F %T') $c Torch gate running -> cancelled pending BP $j" >> "$LOG"; done
    fi
    nt=$(t "ls $TX/gen_$c/raw | grep -c '_s1.mp4$'"); summ="$summ $c:$nt"
  done
  echo "$(date '+%F %T') Torch raw s1 per chunk:$summ; BP jobs: $(echo "$bq" | grep -c . ) ($(echo "$bq" | awk '{print $2}' | sort | uniq -c | tr '\n' ' '))" >> "$LOG"
  if [ -z "$(echo "$bq" | grep .)" ] && [ $left = 0 ]; then echo "$(date '+%F %T') no BP generation job left and all copied: exit" >> "$LOG"; exit 0; fi
  sleep 600
done
