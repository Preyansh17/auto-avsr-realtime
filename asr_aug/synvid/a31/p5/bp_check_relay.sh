#!/bin/bash
# PLAN 7.31.8f relay (Mac, every 5 min): for each chunk in $KS whose BigPurple check finished (BP_CHECK_DONE), copy check.jsonl
# (paths rewritten to Torch) + seed-2 clips to Torch and submit the Torch CPU post job a31p5_man_cNN (p5_post.sbatch).
# When every chunk is posted: merge after all pending a31p5_man_c* (count must give 38 with done manifests), D30_5k_3k chain,
# then exec lp_relay.sh (LP on BigPurple after the merge). Log: a31/p5/bp_check_relay.log.
S=$HOME/.ssh/sockets/pa2753@login.torch.hpc.nyu.edu-22; SVB=/gpfs/scratch/pa2753/synvid; SVT=/scratch/pa2753/synvid
D=$(cd "$(dirname "$0")" && pwd); LOG=$D/bp_check_relay.log; ST=$D/bp_check_relay.state; touch $ST
t() { ssh -o BatchMode=yes -S $S torch "$@" 2>/dev/null; }
b() { ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath=$HOME/.ssh/sockets/bp-mux -o ControlPersist=60m bigpurple "$@" 2>/dev/null | grep -v -E "^Load|requirement"; }
while true; do
  if ! ssh -S $S -O check x 2>/dev/null; then echo "$(date '+%F %T') TORCH SOCKET DOWN (user must re-login)" >> $LOG; sleep 600; continue; fi
  for k in ${KS:?}; do
    c=c$k; grep -qx $c $ST && continue
    b "test -f $SVB/a31/p5/gen_$c/BP_CHECK_DONE && echo yes" | grep -q yes || continue
    G=a31/p5/gen_$c
    ssh -o BatchMode=yes -o ControlPath=$HOME/.ssh/sockets/bp-mux bigpurple "cd $SVB/$G && tar cf - check.jsonl \$(cd raw && ls | grep _s2.mp4 | sed 's#^#raw/#')" 2>/dev/null \
      | t "cd $SVT/$G && tar xf - && sed -i 's#/gpfs/scratch/pa2753/synvid#/scratch/pa2753/synvid#g' check.jsonl && echo copied" | grep -q copied \
      || { echo "$(date '+%F %T') $c copy failed; retry" >> $LOG; continue; }
    nb=$(b "cd $SVB/$G && wc -l < check.jsonl; ls raw | grep -c _s2.mp4"); nt=$(t "cd $SVT/$G && wc -l < check.jsonl; ls raw | grep -c _s2.mp4")
    [ "$nb" = "$nt" ] || { echo "$(date '+%F %T') $c count mismatch BP [$nb] Torch [$nt]; retry" >> $LOG; continue; }
    j=$(t "env A21_ITEMS=$SVT/a31/p5/items_${c}_v7 A21_G=$SVT/$G CH=$c sbatch --parsable -J a31p5_man_$c -A torch_pr_39_general --comment='preemption=yes;requeue=true' --output=$SVT/a31/logs/%x_%j.out --export=ALL $SVT/a31/p5/p5_post.sbatch")
    [ -n "$j" ] || { echo "$(date '+%F %T') $c post submit failed; retry" >> $LOG; continue; }
    echo $c >> $ST; echo "$(date '+%F %T') $c BP check -> Torch ($(echo $nt | tr '\n' ' ')lines/s2), post job $j" >> $LOG
  done
  if [ "$(grep -c . $ST)" = "$(echo $KS | wc -w | tr -d ' ')" ]; then
    out=$(t 'bash -s' <<'EOS'
set -euo pipefail
SV=/scratch/pa2753/synvid; PY=$SV/envs/usr2/bin/python; ACC=torch_pr_39_general; PRE="--comment=preemption=yes;requeue=true"
CON="--constraint=a100|h100|h200"; KD="--kill-on-invalid-dep=yes"; L=$SV/a31/p5/launch_log.txt
mans=$(squeue -u pa2753 -h -o "%i %j" | awk '$2 ~ /^a31p5_man_c/ {printf ":%s", $1}'); nm=$(echo "$mans" | tr ':' '\n' | grep -c . || true)
nd=$(ls $SV/a21/man/xg_v7p5_c*.jsonl | wc -l)
[ $((nm + nd)) = 38 ] || { echo "COUNT man $nm + done $nd != 38"; exit 2; }
dep=""; [ $nm -gt 0 ] && dep="--dependency=afterok$mans"
mg=$(sbatch --parsable $KD $dep --job-name=a31p5_merge --account=$ACC "$PRE" --cpus-per-task=1 --mem=4G --time=0:10:00 --output=$SV/a31/logs/%x_%j.out --wrap="$PY $SV/a31/code/p5_merge.py")
cd $SV; tj=""
for s in 1 3 7 42; do j=$(sbatch --parsable -A $ACC "$PRE" $CON $KD -t 6:00:00 -d afterok:$mg -J a31p5_D30_5k_3k_s$s --export=ALL,ARM=D30_5k_3k,SEED=$s,TRAINER=d,LR=2e-5,UPDATES=3000,WARMUP=100,EVAL_EVERY=100,SHARE=0.30,SYN=$SV/a25/man/x5k_v7.jsonl,SYN_END=0,FREEZE=none,PHOTO=on a24x/code/t.sbatch); tj="$tj:$j"; done
sp=$(sbatch --parsable -A $ACC "$PRE" $CON $KD -d afterok$tj -J a31p5_D30_5k_3k_soup --export=ALL,ARM=D30_5k_3k,SEEDS="1 3 7 42",NAME=soup,ALPHAS=0.75 a24x/code/soup.sbatch)
rd=$(TAG=a31_p5 sbatch --parsable -A $ACC "$PRE" $CON $KD -d afterok:$sp --export=ALL a24x/code/read.sbatch)
echo "$(date) 7.31.8f merge $mg after $nm man/post jobs; D30_5k_3k train$tj soup $sp read a31_p5 $rd" | tee -a $L
EOS
)
    echo "$(date '+%F %T') $out" >> $LOG
    case "$out" in *"7.31.8f merge"*) exec $D/../lp_relay.sh;; *) echo "$(date '+%F %T') merge submit failed; retry" >> $LOG;; esac
  fi
  sleep 300
done
