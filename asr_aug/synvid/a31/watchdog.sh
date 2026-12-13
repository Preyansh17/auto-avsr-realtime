#!/bin/bash
# PLAN 7.31 watchdog (Mac, every 10 min). Exits (waking the session) with one ALERT line when something needs action:
#  - a job of this pipeline (a31*, a29_read, a24x_read) ended FAILED / TIMEOUT / OUT_OF_MEMORY / NODE_FAIL / BOOT_FAIL on Torch or
#    BigPurple since $SINCE and is not yet in watchdog.seen;
#  - a Torch job pending with Reason DependencyNeverSatisfied;
#  - no relay process alive while the pipeline is unfinished (no a31_lp readout json on Torch);
#  - Torch socket down for >= 60 min (user must re-login).
# Restart after handling: SINCE=<same> ./watchdog.sh (seen failures are skipped).
S=$HOME/.ssh/sockets/pa2753@login.torch.hpc.nyu.edu-22; D=$(cd "$(dirname "$0")" && pwd); SEEN=$D/watchdog.seen; LOG=$D/watchdog.log
SINCE=${SINCE:-2026-12-12T16:30}; touch $SEEN; down=0; bdown=0
PAT='^(a31|a29_read|a24x_read)'; BAD='FAILED|TIMEOUT|OUT_OF_ME|NODE_FAIL|BOOT_FAIL'
b() { ssh -o BatchMode=yes -o ConnectTimeout=20 -o ControlMaster=auto -o ControlPath=$HOME/.ssh/sockets/bp-mux -o ControlPersist=60m bigpurple "$@" 2>/dev/null | grep -v -E "^Load|requirement"; }
alert() { echo "ALERT $(date '+%F %T') $*" | tee -a $LOG; exit 0; }
while true; do
  if ssh -S $S -O check x 2>/dev/null; then
    down=0
    tf=$(ssh -o BatchMode=yes -S $S torch "sacct -u pa2753 -S $SINCE -X -n -P -o JobID,JobName,State,ExitCode | grep -E '\|($BAD)' ; squeue -u pa2753 -h -o '%i|%j|PD-%r' | grep DependencyNeverSatisfied" 2>/dev/null \
         | awk -F'|' -v p="$PAT" '$2 ~ p {print "torch:"$1"|"$2"|"$3}')
    fin=$(ssh -o BatchMode=yes -S $S torch 'test -s /scratch/pa2753/synvid/a29/read/a29_read_a31_lp.json && test -s /scratch/pa2753/synvid/a24x/read/read_a31_p5.json && echo done' 2>/dev/null)
  else
    down=$((down + 1)); tf=""; fin=""; [ $down -ge 6 ] && alert "Torch socket down >= 60 min: user must run ssh torchj"
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=20 -o ControlMaster=auto -o ControlPath=$HOME/.ssh/sockets/bp-mux -o ControlPersist=60m bigpurple true 2>/dev/null; then bdown=0
  else bdown=$((bdown + 1)); [ $bdown -ge 6 ] && [ -z "${NOBPALERT:-}" ] && alert "BigPurple unreachable >= 60 min (VPN?): BP jobs unverified, relay stalled"; fi
  bf=$(b "sacct -u pa2753 -S $SINCE -X -n -P -o JobID,JobName,State,ExitCode | grep -E '\|($BAD)'" | awk -F'|' -v p="$PAT" '$2 ~ p {print "bp:"$1"|"$2"|"$3}')
  new=$(printf "%s\n%s\n" "$tf" "$bf" | grep . | while read l; do grep -qxF "$l" $SEEN || echo "$l"; done)
  if [ -n "$new" ]; then echo "$new" >> $SEEN; alert "job failures: $(echo $new | tr '\n' ' ')"; fi
  [ "$fin" = done ] && alert "pipeline finished: a31_lp and a31_p5 readouts exist"
  [ -n "${NORELAY:-}" ] || pgrep -f "relay.sh" >/dev/null || alert "no relay process alive (bp_check_relay / lp_relay died?)"
  echo "$(date '+%F %T') ok (torch down=$down, bp down=$bdown)" >> $LOG
  sleep 600
done
