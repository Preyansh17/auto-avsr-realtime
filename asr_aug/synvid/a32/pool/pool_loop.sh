#!/bin/bash
# PLAN 8.3.6 Mac loop: every 10 min run pool_tick.sh on Torch (failed / timed-out chunks resubmitted, pending chunks moved to the
# soonest account / GPU type, chain submitted once all chunks are done (8 since PLAN 8.3.9)); hourly log BigPurple's A100 start estimate (generation moves
# there only if it becomes sooner than Torch; decided by hand). Stops when the pool check job has ended. Log a32/pool/loop.log.
S=$HOME/.ssh/sockets/pa2753@login.torch.hpc.nyu.edu-22; LOG=$(dirname "$0")/loop.log; i=0
while true; do
  o=$(ssh -o BatchMode=yes -o ControlPath=$S pa2753@login.torch.hpc.nyu.edu 'bash /scratch/pa2753/synvid/a32/code/pool/pool_tick.sh' 2>&1)
  [ $? -eq 255 ] && echo "$(date '+%F %T') TORCH SOCKET DOWN (Preyansh must re-login)" >> "$LOG"
  echo "$o" | sed "s/^/$(date '+%F %T') /" >> "$LOG"
  if [ $((i % 6)) -eq 0 ]; then
    e=$(ssh -o BatchMode=yes -o ConnectTimeout=20 bigpurple 'sbatch --test-only --partition=a100_short --gres=gpu:1 --cpus-per-task=8 --mem=120G --time=14:00:00 --wrap=true' 2>&1 | grep -o "start at [0-9T:-]*")
    echo "$(date '+%F %T') BigPurple a100_short: ${e:-no estimate}" >> "$LOG"
  fi
  echo "$o" | grep -q "chain check [0-9]*: *\(COMPLETED\|FAILED\|CANCELLED\|TIMEOUT\|OUT_OF\)" && { echo "$(date '+%F %T') chain ended" >> "$LOG"; exit 0; }
  i=$((i+1)); sleep 600
done
