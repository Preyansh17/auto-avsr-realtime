#!/bin/bash
# PLAN 7.26b replication relay (Mac, bash 3.2): every 10 min, once BigPurple a25/runs/B_<arm>/soupR2/SOUP_DONE exists, copy
# a25/runs/B_<arm> WITHOUT checkpoints (*.pth, resume*) to Torch, then submit bport_read.sbatch TAG=bport_<arm>R2 (one fp32 chain
# run; bport_read.py applies the confirm rule to B_<arm>R2). Same submit rules as bp_relay.sh: highest-LevelFS account, preemptible
# a100|h100|h200 with --requeue, afterany on queued a26 chain readouts, resubmit on FAILED etc. (3 tries). usage: bp_relay_rep.sh <arm>
set -uo pipefail
ARM=${1:?arm}; TAG=bport_${ARM}R2
TQ=${TMPDIR:-/tmp}/synvid_relay/tq
ST=${TMPDIR:-/tmp}/synvid_relay/bp_relay_rep_$ARM; mkdir -p $ST
BP() { ssh -o BatchMode=yes -o ConnectTimeout=30 -o ControlMaster=auto -o ControlPath=$HOME/.ssh/sockets/bp_relay -o ControlPersist=15m bigpurple "$@" 2>/dev/null; }
acct() { $TQ 'sshare -U -u pa2753 -o Account%40,LevelFS -n' | awk '$1 != "users" {print $2, $1}' | sort -gr | head -1 | awk '{print $2}'; }
queued() { $TQ "squeue -h -u pa2753 -o '%i %j' | awk '\$2 ~ /^a26_(bread|bport_read)/ {print \$1}'" | tr '\n' ':' | sed 's/:$//'; }
while :; do
  bpok=$(BP true && echo ok || echo FAIL); tqok=$($TQ true 2>/dev/null && echo ok || echo FAIL)
  if [ ! -f $ST/relayed ] && BP "test -f /gpfs/scratch/pa2753/synvid/a25/runs/B_$ARM/soupR2/SOUP_DONE"; then
    if BP "cd /gpfs/scratch/pa2753/synvid && tar cf - --exclude='*.pth' --exclude='resume*' a25/runs/B_$ARM" | $TQ "cd /scratch/pa2753/synvid && tar xf -"; then
      $TQ "test -f /scratch/pa2753/synvid/a25/runs/B_$ARM/soupR2/a0.75/evaluation/a20_home.predictions.json" && touch $ST/relayed && echo "$(date) relayed B_$ARM (soupR2)"
    fi
  fi
  if [ -f $ST/relayed ] && [ ! -f $ST/done ]; then
    if [ -f $ST/sub ]; then
      j=$(cut -d' ' -f1 $ST/sub); st=$($TQ "sacct -j $j -X -n -o State%20" | awk 'NR==1{print $1}')
      case "$st" in
        COMPLETED) touch $ST/done;;
        FAILED|CANCELLED*|TIMEOUT|OUT_OF_ME*|NODE_FAIL|PREEMPTED|BOOT_FAIL|DEADLINE)
          n=$(cat $ST/tries 2>/dev/null || echo 1); echo "$(date) readout $TAG job $j ended $st (try $n)"
          [ "$n" -ge 3 ] && { echo "$(date) relay stopped: $TAG failed 3 times"; exit 3; }
          echo $((n + 1)) > $ST/tries; rm -f $ST/sub;;
      esac
    fi
    if [ ! -f $ST/sub ] && [ ! -f $ST/done ]; then
      ac=$(acct); dep=$(queued); [ -n "$dep" ] && dep="--dependency=afterany:$dep" || dep=""
      if [ -n "$ac" ] && j=$($TQ "cd /scratch/pa2753/synvid/a26/code && TAG=$TAG R2REQ=$ARM sbatch --parsable --account=$ac --requeue --comment='preemption=yes;requeue=true' --constraint='a100|h100|h200' $dep --export=ALL bport_read.sbatch") && [ -n "$j" ]; then
        echo "$j $ac" > $ST/sub; [ -f $ST/tries ] || echo 1 > $ST/tries
        $TQ "echo 'a26 7.26b readout $TAG $j $ac $(date +%F) (relay_rep) $dep' >> /scratch/pa2753/synvid/a26/launch_log.txt"
        echo "$(date) submitted $TAG -> $j on $ac $dep"
      fi
    fi
  fi
  echo "$(date +%H:%M) heartbeat: bigpurple $bpok, torch $tqok, $(ls $ST | tr '\n' ' ')"
  [ -f $ST/done ] && { echo "$(date) relay done: $TAG COMPLETED"; exit 0; }
  sleep 600
done
