#!/bin/bash
# PLAN 7.31.6b/c relay (Mac): every 10 min, copy finished BigPurple LX0-6 soup evals (a29/runs/LX<k>/soup/a0.75: evaluation/*.json +
# summary.json) to Torch; when all seven are on Torch, submit the Torch readout a29_read TAG a31_lx, then exit.
S=$HOME/.ssh/sockets/pa2753@login.torch.hpc.nyu.edu-22; BP=/gpfs/scratch/pa2753/synvid/a29/runs; TO=/scratch/pa2753/synvid/a29/runs
LOG=$(dirname "$0")/lx_relay.log; t() { ssh -o BatchMode=yes -S $S torch "$@" 2>/dev/null; }
b() { ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath=$HOME/.ssh/sockets/bp-mux -o ControlPersist=60m bigpurple "$@" 2>/dev/null | grep -v -E "^Load|requirement"; }
while true; do
  if ! ssh -S $S -O check x 2>/dev/null; then echo "$(date '+%F %T') TORCH SOCKET DOWN (user must re-login)" >> "$LOG"; sleep 600; continue; fi
  n=0
  for k in 0 1 2 3 4 5 6; do
    if t "test -s $TO/LX$k/soup/a0.75/evaluation/a20_home.predictions.json && echo yes" | grep -q yes; then n=$((n+1)); continue; fi
    if b "test -f $BP/LX$k/soup/SOUP_DONE && test -s $BP/LX$k/soup/a0.75/summary.json && echo yes" | grep -q yes; then
      ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath=$HOME/.ssh/sockets/bp-mux bigpurple "cd $BP/LX$k/soup && tar cf - a0.75/summary.json a0.75/evaluation ingredients.txt" 2>/dev/null \
        | ssh -S $S torch "mkdir -p $TO/LX$k/soup && cd $TO/LX$k/soup && tar xf -" && echo "$(date '+%F %T') LX$k soup eval -> Torch" >> "$LOG" && n=$((n+1))
    fi
  done
  if [ $n = 7 ]; then  # 7.31.6c: all seven LX folds trained on BigPurple
    r=$(t "cd /scratch/pa2753/synvid && TAG=a31_lx sbatch --parsable -A torch_pr_39_general --comment='preemption=yes;requeue=true' --constraint='a100|h100|h200|l40s' --export=ALL a29/code/a29_read.sbatch")
    echo "$(date '+%F %T') all LX0-6 soup evals on Torch; readout a31_lx $r" | tee -a "$LOG" | t "cat >> /scratch/pa2753/synvid/a31/launch_LX.txt"; exit 0
  fi
  sleep 600
done
