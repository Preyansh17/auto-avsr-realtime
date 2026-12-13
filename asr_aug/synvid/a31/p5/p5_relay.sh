#!/bin/bash
# PLAN 7.31.8 P5 relay + balancer (Mac) = c2x/bp_relay.sh for the 38 P5 chunks. Every 10 min: copy finished BigPurple seed-1 raw
# clips into Torch a31/p5/gen_c<k>/raw (never overwrite); cancel a PENDING BigPurple job whose Torch gate is RUNNING; give a chunk whose
# Torch gate is PENDING with start > 2 h (or N/A) a BigPurple job, taking chunks from c37 downward (Torch starts from c00), at most
# MAXBP BigPurple P5 jobs queued+running. Log a31/p5/relay.log. Exits when every chunk's Torch manifest job is gone from the queue.
S=$HOME/.ssh/sockets/pa2753@login.torch.hpc.nyu.edu-22; BPR=/gpfs/scratch/pa2753/synvid; BP=$BPR/a31/p5; TO=/scratch/pa2753/synvid/a31/p5
MAXBP=${MAXBP:-10}; LOG=$(dirname "$0")/relay.log; t() { ssh -o BatchMode=yes -S $S torch "$@" 2>/dev/null; }; b() { ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath=$HOME/.ssh/sockets/bp-mux -o ControlPersist=30m bigpurple "$@" 2>/dev/null | grep -v -E "^Load|requirement"; }
while true; do
  now=$(date +%s); tq=$(t 'squeue -u pa2753 -h --start -o "%j %T %S"'); bq=$(b 'squeue -u pa2753 -h -o "%j %T %i"')
  [ -z "$tq" ] && ! ssh -S $S -O check x 2>/dev/null && { echo "$(date '+%F %T') TORCH SOCKET DOWN (user must re-login)" >> "$LOG"; sleep 600; continue; }
  if ! echo "$tq" | grep -q "a31p5_man_c"; then  # 7.31.8c: exit only on a positive count of 0 (a failed squeue is not "done")
    nm=$(t 'squeue -u pa2753 -h -o %j | grep -c a31p5_man_c; echo rc=$?' | tr '\n' ' ')
    case "$nm" in "0 rc=1 ") echo "$(date '+%F %T') all P5 manifests done" >> "$LOG"; exit 0;; *) echo "$(date '+%F %T') queue read failed ($nm); retry" >> "$LOG"; sleep 600; continue;; esac
  fi
  nbp=$(echo "$bq" | grep -c a31p5_bp_ || true)
  for k in $(seq 37 -1 0); do
    c=$(printf c%02d $k); d=gen_$c
    echo "$tq" | grep -q "^a31p5_man_$c " || continue
    tg=$(echo "$tq" | awk -v n=a31p5_g_$c '$1==n {print $2, $3}'); bj=$(echo "$bq" | awk -v n=a31p5_bp_$c '$1==n {print $2, $3}')
    if [ "${tg%% *}" = RUNNING ] && [ "${bj%% *}" = PENDING ]; then
      b "scancel ${bj##* }"; echo "$(date '+%F %T') $d Torch running -> cancelled BP ${bj##* }" >> "$LOG"
    elif [ "${tg%% *}" = PENDING ] && [ -z "$bj" ] && [ "$nbp" -lt "$MAXBP" ] && ! b "test -f $BP/$d/BP_DONE && echo yes" | grep -q yes \
         && [ "$(t "ls $TO/$d/raw 2>/dev/null | grep -c _s1.mp4")" -lt "$(t "wc -l < $TO/items_${c}_v7/items.jsonl")" ]; then  # 7.31.8c: skip chunks Torch already has
      st=${tg#* }; es=$( [ "$st" = N/A ] && echo 0 || date -j -f "%Y-%m-%dT%H:%M:%S" "$st" +%s 2>/dev/null || echo 0)
      if [ "$es" = 0 ] || [ $((es - now)) -gt 7200 ]; then
        j=$(b "cd $BPR && A21_ITEMS=$BP/items_${c}_v7 A21_G=$BP/$d sbatch --parsable --job-name=a31p5_bp_$c --export=ALL a31/code/bp_gen_p5.sbatch")
        nbp=$((nbp + 1)); echo "$(date '+%F %T') $d Torch start $st -> BP job $j" >> "$LOG"
      fi
    fi
    bp=$(b "cd $BP/$d/raw 2>/dev/null && find . -name '*_s1.mp4' -mmin +2 | sort")
    [ -z "$bp" ] && continue
    have=$(t "mkdir -p $TO/$d/raw; cd $TO/$d/raw && ls | grep _s1.mp4")
    new=$(comm -23 <(echo "$bp" | grep mp4 | sed 's#^\./##' | sort) <(echo "$have" | sort))
    if [ -n "$new" ]; then
      ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath=$HOME/.ssh/sockets/bp-mux -o ControlPersist=30m bigpurple "cd $BP/$d/raw && tar cf - $(echo $new)" 2>/dev/null | ssh -S $S torch "cd $TO/$d/raw && tar xkf -" \
        && echo "$(date '+%F %T') $d +$(echo "$new" | wc -l) clips -> Torch" >> "$LOG"
    fi
  done
  sleep 600
done
