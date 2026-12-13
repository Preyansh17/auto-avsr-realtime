#!/bin/bash
# PLAN 7.31.6 C2X relay + balancer (Mac), every 10 min until every chunk is generated and its clips are on Torch:
#  - copy finished BigPurple seed-1 raw clips (older than 2 min) into Torch a31/c2x/x/gen_F<f>_c<k>/raw, never overwriting;
#  - balance: a chunk whose Torch gate job is RUNNING has its PENDING BigPurple job cancelled; a chunk whose Torch gate is still
#    PENDING with a start estimate > 2 h away (or N/A), and no BigPurple job, gets one (bp_gen_x.sbatch). Log a31/c2x/relay.log.
S=$HOME/.ssh/sockets/pa2753@login.torch.hpc.nyu.edu-22; BPR=/gpfs/scratch/pa2753/synvid; BP=$BPR/a31/c2x/x; TO=/scratch/pa2753/synvid/a31/c2x/x
LOG=$(dirname "$0")/relay.log; t() { ssh -o BatchMode=yes -S $S torch "$@" 2>/dev/null; }; b() { ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath=$HOME/.ssh/sockets/bp-mux -o ControlPersist=30m bigpurple "$@" 2>/dev/null | grep -v -E "^Load|requirement"; }
while true; do
  done_all=1; now=$(date +%s)
  tq=$(t 'squeue -u pa2753 -h --start -o "%j %T %S"'); bq=$(b 'squeue -u pa2753 -h -o "%j %T %i"')
  for f in 1 2; do for k in $(seq 0 11); do
    c=$(printf c%02d $k); d=gen_F${f}_$c
    tg=$(echo "$tq" | awk -v n=a31x_g_F${f}_$c '$1==n {print $2, $3}'); bj=$(echo "$bq" | awk -v n=a31x_bp_F${f}_$c '$1==n {print $2, $3}')
    tdone=$(t "test -s $TO/$d/g5/a/judge.jsonl && echo yes")
    [ -n "$tdone" ] && continue
    done_all=0
    if [ "${tg%% *}" = RUNNING ] && [ "${bj%% *}" = PENDING ]; then
      b "scancel ${bj##* }" ; echo "$(date '+%F %T') $d Torch running -> cancelled BP ${bj##* }" >> "$LOG"
    elif [ "${tg%% *}" = PENDING ] && [ -z "$bj" ] && ! b "test -f $BP/$d/BP_DONE && echo yes" | grep -q yes; then
      st=${tg#* }; es=$( [ "$st" = N/A ] && echo 0 || date -j -f "%Y-%m-%dT%H:%M:%S" "$st" +%s 2>/dev/null || echo 0)
      if [ "$es" = 0 ] || [ $((es - now)) -gt 7200 ]; then
        j=$(b "cd $BPR && A21_ITEMS=$BP/items_F${f}_$c A21_G=$BP/$d sbatch --parsable --job-name=a31x_bp_F${f}_$c --export=ALL a31/code/bp_gen_x.sbatch")
        echo "$(date '+%F %T') $d Torch start $st -> BP job $j" >> "$LOG"
      fi
    fi
    bp=$(b "cd $BP/$d/raw 2>/dev/null && find . -name '*_s1.mp4' -mmin +2 | sort")
    have=$(t "mkdir -p $TO/$d/raw; cd $TO/$d/raw && ls | grep _s1.mp4")
    new=$(comm -23 <(echo "$bp" | grep mp4 | sed 's#^\./##' | sort) <(echo "$have" | sort))
    if [ -n "$new" ]; then
      ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath=$HOME/.ssh/sockets/bp-mux -o ControlPersist=30m bigpurple "cd $BP/$d/raw && tar cf - $(echo $new)" 2>/dev/null | ssh -S $S torch "cd $TO/$d/raw && tar xkf -" \
        && echo "$(date '+%F %T') $d +$(echo "$new" | wc -l) clips -> Torch" >> "$LOG"
    fi
  done; done
  [ $done_all = 1 ] && { echo "$(date '+%F %T') all 24 chunks judged on Torch" >> "$LOG"; exit 0; }
  ssh -S $S -O check x 2>/dev/null || echo "$(date '+%F %T') TORCH SOCKET DOWN (user must re-login)" >> "$LOG"
  sleep 600
done
