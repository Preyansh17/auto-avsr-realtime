#!/bin/bash
# PLAN 8.3.9 LV-400 / LS-400 relay (Mac, every 10 min; copy of a31/lp_relay.sh logic):
#  1. wait for the Torch LV-400 chain (pool_tick: 8 chunk manifests -> merges x400_v5h{1,2} -> recrop only:v5p -> poolcheck POOL_NCH=4);
#     gate fail (check_n400.json gate_pass false) or merge QA stop -> no LVs (logged STOP), LSs still read out;
#  2. copy the x400_v5h npz into the BigPurple mirror + both manifests (md5 + file-count checked), submit LVs0-6 (a31/code/l_bp_submit.sh G=LVs);
#  3. copy each finished LSs / LVs soup eval to Torch; when all are there submit the Torch readout a29_read TAG a32_lv4, then exit.
# LSs0-6 were submitted on BigPurple by hand at 2026-12-14 02:03 (no dependency). Log a32/pool/lv4_relay.log.
S=$HOME/.ssh/sockets/pa2753@login.torch.hpc.nyu.edu-22; SVB=/gpfs/scratch/pa2753/synvid; SVT=/scratch/pa2753/synvid
BP=$SVB/a29/runs; TO=$SVT/a29/runs; LOG=$(dirname "$0")/lv4_relay.log
t() { ssh -o BatchMode=yes -o ControlPath=$S pa2753@login.torch.hpc.nyu.edu "$@" 2>/dev/null; }
b() { ssh -o BatchMode=yes -o ConnectTimeout=20 -o ControlMaster=auto -o ControlPath=$HOME/.ssh/sockets/bp-mux -o ControlPersist=60m bigpurple "$@" 2>/dev/null | grep -v -E "^Load|requirement"; }
stage=wait; GS="LSs LVs"
while true; do
  if [ -z "$(t 'echo ok')" ]; then echo "$(date '+%F %T') TORCH SOCKET DOWN (Preyansh must re-login)" >> "$LOG"; sleep 600; continue; fi
  if [ $stage = wait ]; then
    st=$(t "cd $SVT/a32/pool; q=\$(awk '/^recrop/ {print \$4}' chain_ids.txt 2>/dev/null); [ -n \"\$q\" ] && echo check=\$(sacct -n -X -j \$q -o State | head -1 | tr -d ' ');
            grep -h 'merge' chain_ids.txt 2>/dev/null | awk '{print \$NF}' | while read m; do echo merge=\$(sacct -n -X -j \$m -o State | head -1 | tr -d ' '); done;
            test -s check_n400.json && python3 -c 'import json; print(\"gate=%s\" % json.load(open(\"check_n400.json\"))[\"gate_pass\"])'")
    case "$st" in
      *gate=True*) if t "test -s $SVT/a25/man/x400_v5h1.jsonl && test -s $SVT/a25/man/x400_v5h2.jsonl && echo y" | grep -q y; then
                     stage=copy; echo "$(date '+%F %T') LV-400 gate passed" >> "$LOG"; fi;;
      *gate=False*) echo "$(date '+%F %T') LV-400 gate FAILED (check_n400.json): STOP, no LVs (8.3.2 rule); LSs still read out" >> "$LOG"; GS="LSs"; stage=soups;;
      *merge=FAILED*|*check=CANCELLED*|*check=FAILED*) if ! echo "$st" | grep -q gate=; then
                     echo "$(date '+%F %T') LV-400 chain stopped ($(echo $st | tr '\n' ' ')): no LVs; LSs still read out" >> "$LOG"; GS="LSs"; stage=soups; fi;;
    esac
  fi
  if [ $stage = copy ]; then
    t "cd / && cat $SVT/a25/man/x400_v5h1.jsonl $SVT/a25/man/x400_v5h2.jsonl | python3 -c \"import json,sys; [print(json.loads(l)['video_path'].lstrip('/')) for l in sys.stdin]\" > /tmp/pa_lv4_files.txt; tar cf - -T /tmp/pa_lv4_files.txt" \
      | b "cd $SVB/mirror && tar xf - && echo extracted" | grep -q extracted || { echo "$(date '+%F %T') npz copy failed; retry" >> "$LOG"; sleep 600; continue; }
    ok=1
    for f in 1 2; do m=x400_v5h$f.jsonl
      t "cat $SVT/a25/man/$m" | b "cat > $SVB/a25/man/$m"; mt=$(t "md5sum < $SVT/a25/man/$m"); mb=$(b "md5sum < $SVB/a25/man/$m")
      nb=$(b "cd $SVB && python3 -c \"import json,os; r=[json.loads(l) for l in open('a25/man/$m')]; print(sum(os.path.exists('$SVB/mirror'+x['video_path']) for x in r), len(r))\"")
      set -- $nb; echo "$(date '+%F %T') $m md5 $mt vs $mb, npz $nb" >> "$LOG"
      [ "$mt" = "$mb" ] && [ -n "$1" ] && [ "$1" = "$2" ] || ok=0
    done
    if [ $ok = 1 ]; then b "cd $SVB && G=LVs bash a31/code/l_bp_submit.sh" >> "$LOG"; t "cat >> $SVT/a32/pool/launch_log.txt" < <(tail -7 "$LOG"); stage=soups
    else echo "$(date '+%F %T') LV-400 copy check failed; retry" >> "$LOG"; sleep 600; continue; fi
  fi
  if [ $stage = soups ]; then
    n=0; need=0
    for G in $GS; do for k in 0 1 2 3 4 5 6; do need=$((need+1))
      if t "test -s $TO/$G$k/soup/a0.75/evaluation/a20_home.predictions.json && echo yes" | grep -q yes; then n=$((n+1)); continue; fi
      if b "test -f $BP/$G$k/soup/SOUP_DONE && test -s $BP/$G$k/soup/a0.75/summary.json && echo yes" | grep -q yes; then
        ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath=$HOME/.ssh/sockets/bp-mux bigpurple "cd $BP/$G$k/soup && tar cf - a0.75/summary.json a0.75/evaluation ingredients.txt" 2>/dev/null \
          | ssh -o BatchMode=yes -o ControlPath=$S pa2753@login.torch.hpc.nyu.edu "mkdir -p $TO/$G$k/soup && cd $TO/$G$k/soup && tar xf -" && echo "$(date '+%F %T') $G$k soup eval -> Torch" >> "$LOG" && n=$((n+1))
      fi
    done; done
    echo "$(date '+%F %T') soups on Torch $n/$need ($GS)" >> "$LOG"
    if [ $n = $need ]; then
      r=$(t "cd $SVT && TAG=a32_lv4 sbatch --parsable -A torch_pr_39_general --comment='preemption=yes;requeue=true' --requeue --constraint='a100|h100|h200|l40s' --export=ALL a29/code/a29_read.sbatch")
      echo "$(date '+%F %T') all soups ($GS) on Torch; readout a29_read TAG a32_lv4 job $r" >> "$LOG"
      echo "$(date +%F_%T) PLAN 8.3.9 readout a29_read TAG a32_lv4 job $r" | t "cat >> $SVT/a32/pool/launch_log.txt"; exit 0
    fi
  fi
  sleep 600
done
