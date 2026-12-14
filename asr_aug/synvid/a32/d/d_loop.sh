#!/bin/bash
# PLAN 8.4.7 Mac loop: every 10 min run d_tick.sh on Torch; stops when the phase D readout job has ended. Log a32/d/loop.log.
S=$HOME/.ssh/sockets/pa2753@login.torch.hpc.nyu.edu-22; LOG=$(dirname "$0")/loop.log
while true; do
  o=$(ssh -o BatchMode=yes -o ControlPath=$S pa2753@login.torch.hpc.nyu.edu 'bash /scratch/pa2753/synvid/a32/code/d/d_tick.sh' 2>&1)
  [ $? -eq 255 ] && echo "$(date '+%F %T') TORCH SOCKET DOWN (Preyansh must re-login)" >> "$LOG"
  echo "$o" | sed "s/^/$(date '+%F %T') /" >> "$LOG"
  echo "$o" | grep -q "phase D readout [0-9]*: *\(COMPLETED\|FAILED\|CANCELLED\|TIMEOUT\|OUT_OF\)" && { echo "$(date '+%F %T') readout ended" >> "$LOG"; exit 0; }
  echo "$o" | grep -q "STOP" && { echo "$(date '+%F %T') stop condition logged; loop ends" >> "$LOG"; exit 0; }
  sleep 600
done
