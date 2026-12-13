#!/bin/bash
# PLAN 7.31.8d LP on BigPurple (Mac relay, every 10 min):
#  1. wait for the Torch P5 merge (a31/p5/merge.json with p5_kept >= 60 % and a25/man/x5k_v7.jsonl, merge job gone from the queue);
#  2. copy the P5 npz (rows of a25/man/p5_v7.jsonl) into the BigPurple mirror and x5k_v7.jsonl into BigPurple a25/man (md5-checked);
#     the 1,051 x1200_v7 npz are already there (md5 4ede39c0 manifest, all files present);
#  3. submit LP0-6 on BigPurple (a31/code/l_bp_submit.sh G=LP);
#  4. copy each finished soup eval to Torch; when all seven are there submit the Torch readout a29_read TAG a31_lp, then exit.
S=$HOME/.ssh/sockets/pa2753@login.torch.hpc.nyu.edu-22; SVB=/gpfs/scratch/pa2753/synvid; SVT=/scratch/pa2753/synvid
BP=$SVB/a29/runs; TO=$SVT/a29/runs; LOG=$(dirname "$0")/lp_relay.log; t() { ssh -o BatchMode=yes -S $S torch "$@" 2>/dev/null; }
b() { ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath=$HOME/.ssh/sockets/bp-mux -o ControlPersist=60m bigpurple "$@" 2>/dev/null | grep -v -E "^Load|requirement"; }
stage=wait
while true; do
  if ! ssh -S $S -O check x 2>/dev/null; then echo "$(date '+%F %T') TORCH SOCKET DOWN (user must re-login)" >> "$LOG"; sleep 600; continue; fi
  if [ $stage = wait ]; then
    st=$(t "cd $SVT; q=\$(squeue -u pa2753 -h -n a31p5_merge -o %i | wc -l); echo q=\$q; test -s a31/p5/merge.json && python3 -c 'import json; r=json.load(open(\"a31/p5/merge.json\")); print(\"frac=%s\" % r[\"frac\"])'; test -s a25/man/x5k_v7.jsonl && echo x5k=yes")
    case "$st" in
      *q=0*frac=*x5k=yes*)
        fr=$(echo "$st" | sed -n 's/.*frac=\([0-9.]*\).*/\1/p')
        if python3 -c "import sys; sys.exit(0 if float('$fr') >= 0.6 else 1)"; then stage=copy; echo "$(date '+%F %T') merge done frac $fr" >> "$LOG"
        else echo "$(date '+%F %T') merge frac $fr < 0.6: STOP, no LP (7.31.8 rule)" >> "$LOG"; exit 3; fi;;
      *q=0*) if ! t "squeue -u pa2753 -h -o %j" | grep -q a31p5_man_c; then
               if [ -n "$(t 'echo ok')" ]; then echo "$(date '+%F %T') merge job gone but no merge output: check (failed?)" >> "$LOG"; exit 4; fi; fi;;
    esac
  fi
  if [ $stage = copy ]; then
    t "cd / && python3 -c \"import json; [print(json.loads(l)['video_path'].lstrip('/')) for l in open('$SVT/a25/man/p5_v7.jsonl')]\" > /tmp/pa_p5_files.txt; tar cf - -T /tmp/pa_p5_files.txt" \
      | b "cd $SVB/mirror && tar xf - && echo extracted" | grep -q extracted || { echo "$(date '+%F %T') npz copy failed; retry" >> "$LOG"; sleep 600; continue; }
    t "cat $SVT/a25/man/x5k_v7.jsonl" | b "cat > $SVB/a25/man/x5k_v7.jsonl"
    mt=$(t "md5sum < $SVT/a25/man/x5k_v7.jsonl"); mb=$(b "md5sum < $SVB/a25/man/x5k_v7.jsonl")
    nb=$(b "cd $SVB && python3 -c \"import json,os; r=[json.loads(l) for l in open('a25/man/x5k_v7.jsonl')]; print(sum(os.path.exists('$SVB/mirror'+x['video_path']) for x in r), len(r))\"")
    set -- $nb
    if [ "$mt" = "$mb" ] && [ -n "$1" ] && [ "$1" = "$2" ]; then
      echo "$(date '+%F %T') x5k_v7 on BigPurple: md5 ok, npz $1/$2" >> "$LOG"
      b "G=LP bash $SVB/a31/code/l_bp_submit.sh" >> "$LOG"; stage=soups
    else echo "$(date '+%F %T') x5k_v7 check failed (md5 $mt vs $mb, npz $nb); retry" >> "$LOG"; sleep 600; continue; fi
  fi
  if [ $stage = soups ]; then
    n=0
    for k in 0 1 2 3 4 5 6; do
      if t "test -s $TO/LP$k/soup/a0.75/evaluation/a20_home.predictions.json && echo yes" | grep -q yes; then n=$((n+1)); continue; fi
      if b "test -f $BP/LP$k/soup/SOUP_DONE && test -s $BP/LP$k/soup/a0.75/summary.json && echo yes" | grep -q yes; then
        ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath=$HOME/.ssh/sockets/bp-mux bigpurple "cd $BP/LP$k/soup && tar cf - a0.75/summary.json a0.75/evaluation ingredients.txt" 2>/dev/null \
          | ssh -S $S torch "mkdir -p $TO/LP$k/soup && cd $TO/LP$k/soup && tar xf -" && echo "$(date '+%F %T') LP$k soup eval -> Torch" >> "$LOG" && n=$((n+1))
      fi
    done
    if [ $n = 7 ]; then
      r=$(t "cd $SVT && TAG=a31_lp sbatch --parsable -A torch_pr_39_general --comment='preemption=yes;requeue=true' --constraint='a100|h100|h200|l40s' --export=ALL a29/code/a29_read.sbatch")
      echo "$(date '+%F %T') all LP0-6 soup evals on Torch; readout a31_lp $r" | tee -a "$LOG" | t "cat >> $SVT/a31/launch_LP.txt"; exit 0
    fi
  fi
  sleep 600
done
