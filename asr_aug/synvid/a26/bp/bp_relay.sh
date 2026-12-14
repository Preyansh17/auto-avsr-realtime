#!/bin/bash
# PLAN 7.26b relay (runs on the Mac, macOS bash 3.2): every 10 min, for each BigPurple arm whose soups are all done
# (SOUP_DONE), copy its a25/runs/<arm> dir WITHOUT checkpoints (*.pth, resume*) to the same path on Torch (eval files,
# summaries, logs only); then submit the Torch readouts as their inputs complete: TRallR2 -> b_read TAG=br; TRallx4 ->
# b_read TAG=x4; all B-port soups + TRallR2 -> bport_read TAG=bport. Account = highest LevelFS at submit; preemptible
# a100|h100|h200 (the chain env has no sm_100 kernels, so never B200). Each readout waits (afterany) for every earlier
# chain readout still queued (B0 25485115 and the relay's own), so two jobs never write one LM cache at once. A readout
# that ends FAILED / CANCELLED / TIMEOUT / OOM / NODE_FAIL is resubmitted (at most 3 tries). Heartbeat line every poll.
# Exits when all three readouts COMPLETED, or a readout failed 3 times. State: $ST. usage: bp_relay.sh
set -uo pipefail
TQ=${TMPDIR:-/tmp}/synvid_relay/tq
ST=${TMPDIR:-/tmp}/synvid_relay/bp_relay_state; mkdir -p $ST
# one multiplexed connection (BigPurple drops bursts of fresh logins; socket path must stay < 104 chars on macOS); module messages go to stderr, stdout is clean for tar
BP() { ssh -o BatchMode=yes -o ConnectTimeout=30 -o ControlMaster=auto -o ControlPath=$HOME/.ssh/sockets/bp_relay -o ControlPersist=15m bigpurple "$@" 2>/dev/null; }
B0=25485115
# arm:soup[,soup] (no associative arrays in bash 3.2)
NEED="TRallR2:soup TRallx4:soup B_T0_nophoto:soup B_T0_lr1:soup B_T0_lr4:soup B_D30_lr1:soup B_D30_lr4:soup B_D30_fzE:soup
  B_D30_fz:soup B_D30_tail:soup B_T0_2k1:soup B_T0_3k:soup,soupR2 B_D30_1k2_3k:soup B_D30_1k2:soup"
acct() { $TQ 'sshare -U -u pa2753 -o Account%40,LevelFS -n' | awk '$1 != "users" {print $2, $1}' | sort -gr | head -1 | awk '{print $2}'; }
queued() { local ids="$B0" f; for f in $ST/sub_*; do [ -f "$f" ] && ids="$ids,$(cut -d' ' -f1 $f)"; done
  $TQ "squeue -h -j $ids -o %i 2>/dev/null" | tr '\n' ':' | sed 's/:$//'; }
submit() {  # tag script
  local tag=$1 ac j dep n st
  if [ -f $ST/sub_$tag ]; then
    j=$(cut -d' ' -f1 $ST/sub_$tag); st=$($TQ "sacct -j $j -X -n -o State%20" | awk 'NR==1{print $1}')
    case "$st" in
      COMPLETED) touch $ST/done_$tag; return 0;;
      FAILED|CANCELLED*|TIMEOUT|OUT_OF_ME*|NODE_FAIL|PREEMPTED|BOOT_FAIL|DEADLINE)
        n=$(cat $ST/tries_$tag 2>/dev/null || echo 1); echo "$(date) readout $tag job $j ended $st (try $n)"
        [ "$n" -ge 3 ] && { touch $ST/giveup_$tag; return 1; }
        echo $((n + 1)) > $ST/tries_$tag; rm -f $ST/sub_$tag;;
      *) return 0;;
    esac
  fi
  ac=$(acct); [ -n "$ac" ] || return 1
  dep=$(queued); [ -n "$dep" ] && dep="--dependency=afterany:$dep" || dep=""
  j=$($TQ "cd /scratch/pa2753/synvid/a26/code && TAG=$tag sbatch --parsable --account=$ac --requeue --comment='preemption=yes;requeue=true' --constraint='a100|h100|h200' $dep --export=ALL $2") || return 1
  [ -n "$j" ] || return 1
  echo "$j $ac" > $ST/sub_$tag; [ -f $ST/tries_$tag ] || echo 1 > $ST/tries_$tag
  $TQ "echo 'a26 7.26b readout $tag $j $ac $(date +%F) (relay) $dep' >> /scratch/pa2753/synvid/a26/launch_log.txt"
  echo "$(date) submitted $tag -> $j on $ac $dep"; }
while :; do
  bpok=$(BP true && echo ok || echo FAIL); tqok=$($TQ true 2>/dev/null && echo ok || echo FAIL)
  done_list=$(BP "cd /gpfs/scratch/pa2753/synvid/a25/runs && ls -d */soup*/SOUP_DONE 2>/dev/null")  # one call per poll
  for spec in $NEED; do
    arm=${spec%%:*}; [ -f $ST/relayed_$arm ] && continue; ok=1
    for nm in $(echo ${spec#*:} | tr , ' '); do echo "$done_list" | grep -qx "$arm/$nm/SOUP_DONE" || ok=0; done
    [ $ok = 1 ] || continue
    if BP "cd /gpfs/scratch/pa2753/synvid && tar cf - --exclude='*.pth' --exclude='resume*' a25/runs/$arm" | $TQ "cd /scratch/pa2753/synvid && tar xf -"; then
      $TQ "test -f /scratch/pa2753/synvid/a25/runs/$arm/soup/a0.75/evaluation/a20_home.predictions.json" && touch $ST/relayed_$arm && echo "$(date) relayed $arm"
    fi
  done
  [ -f $ST/relayed_TRallR2 ] && submit br b_read.sbatch
  [ -f $ST/relayed_TRallx4 ] && submit x4 b_read.sbatch
  all=1; for spec in $NEED; do [ -f $ST/relayed_${spec%%:*} ] || all=0; done
  [ $all = 1 ] && submit bport bport_read.sbatch
  nr=$(ls $ST | grep -c '^relayed_'); echo "$(date +%H:%M) heartbeat: bigpurple $bpok, torch $tqok, relayed $nr/14, readouts $(ls $ST | grep '^sub_\|^done_' | tr '\n' ' ')"
  ls $ST | grep -q '^giveup_' && { echo "$(date) relay stopped: a readout failed 3 times ($(ls $ST | grep giveup_))"; exit 3; }
  [ -f $ST/done_br ] && [ -f $ST/done_x4 ] && [ -f $ST/done_bport ] && { echo "$(date) relay done: br, x4, bport readouts COMPLETED"; exit 0; }
  sleep 600
done
