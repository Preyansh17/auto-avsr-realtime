#!/bin/bash
# PLAN 7.31.8e: Torch refuses `scontrol update Dependency` for users, so rebuild the tail of the P5 chain:
# 1. every pending gate a31p5_g_cNN (general) gets a tandon_advanced twin (twin_gate.sbatch; first to start wins);
# 2. a new man job per chunk waits on afterok:A?afterok:B; the old man jobs, merge, D30_5k_3k chain and a24x read are cancelled;
# 3. merge resubmitted after all new man jobs, then D30_5k_3k (4 seeds + soup + a24x read a31_p5). LP is on BigPurple (lp_relay).
set -euo pipefail
SV=/scratch/pa2753/synvid; A=$SV/a24; P=$SV/a31/p5; L=$P/launch_log.txt; PY=$SV/envs/usr2/bin/python; ACC=torch_pr_39_general
PRE="--comment=preemption=yes;requeue=true"; CON="--constraint=a100|h100|h200"; KD="--kill-on-invalid-dep=yes"
export PIPE=one A21_PROMPT_PREFIX="semg3person " LTX_EXTRA="--lora $A/s8/train_iphone/checkpoints/step_02000/weights.safetensors 1.0"
echo "$(date) 7.31.8e tandon twins + chain rebuild" >> $L
newm=""; oldm=""
for ga in $(squeue -u pa2753 -h -t PD -o "%i %j %a" | awk '$2 ~ /^a31p5_g_c/ && $3 == "torch_pr_39_general" {print $1}'); do
  name=$(squeue -h -j $ga -o %j); c=${name#a31p5_g_}; IT=$P/items_${c}_v7; OUTD=$P/gen_$c
  gb=$(squeue -u pa2753 -h -n $name -o "%i %a" | awk '$2 == "torch_pr_39_tandon_advanced" {print $1}')
  [ -n "$gb" ] || gb=$(env A21_ITEMS=$IT A21_G=$OUTD SEED=1 NOSCORE=1 sbatch --parsable --job-name=$name --account=torch_pr_39_tandon_advanced \
       --partition=a100_tandon,h100_tandon,h200_tandon --output=$SV/a31/logs/%x_%j.out --export=ALL $P/twin_gate.sbatch)
  om=$(squeue -u pa2753 -h -n a31p5_man_$c -o %i | tr '\n' ' ')
  m=$(sbatch --parsable --dependency="afterok:$ga?afterok:$gb" --job-name=a31p5_man_$c --account=$ACC "$PRE" --cpus-per-task=2 --mem=8G \
      --time=0:20:00 --output=$SV/a31/logs/%x_%j.out --wrap="export PYTHONNOUSERSITE=1 A21_ITEMS=$IT; $PY $SV/a21/code/a21_post.py $OUTD train xg_v7p5_$c")
  newm="$newm:$m"; oldm="$oldm $om"
  echo "$c gate A $ga twin B $gb man $m ($(scontrol show job $m | grep -oE 'Dependency=[^ ]*')) replaces man $om" | tee -a $L
done
nd=$(ls $SV/a21/man/xg_v7p5_c*.jsonl | wc -l); nn=$(echo "$newm" | tr ':' '\n' | grep -c .)
[ $((nd + nn)) = 38 ] || { echo "manifests $nd + new man $nn != 38: STOP before cancelling"; exit 2; }
old=$(squeue -u pa2753 -h -o "%i %j" | awk '$2 == "a31p5_merge" || $2 ~ /^a31p5_D30_5k_3k_/ || $2 == "a24x_read" {print $1}' | tr '\n' ' ')
scancel $old $oldm; echo "cancelled old merge/D30/read: $old; old man: $oldm" | tee -a $L
mg=$(sbatch --parsable $KD --dependency=afterok$newm --job-name=a31p5_merge --account=$ACC "$PRE" --cpus-per-task=1 --mem=4G \
     --time=0:10:00 --output=$SV/a31/logs/%x_%j.out --wrap="$PY $SV/a31/code/p5_merge.py")
cd $SV; tj=""
for s in 1 3 7 42; do j=$(sbatch --parsable -A $ACC "$PRE" $CON $KD -t 6:00:00 -d afterok:$mg -J a31p5_D30_5k_3k_s$s --export=ALL,ARM=D30_5k_3k,SEED=$s,TRAINER=d,LR=2e-5,UPDATES=3000,WARMUP=100,EVAL_EVERY=100,SHARE=0.30,SYN=$SV/a25/man/x5k_v7.jsonl,SYN_END=0,FREEZE=none,PHOTO=on a24x/code/t.sbatch); tj="$tj:$j"; done
sp=$(sbatch --parsable -A $ACC "$PRE" $CON $KD -d afterok$tj -J a31p5_D30_5k_3k_soup --export=ALL,ARM=D30_5k_3k,SEEDS="1 3 7 42",NAME=soup,ALPHAS=0.75 a24x/code/soup.sbatch)
rd=$(TAG=a31_p5 sbatch --parsable -A $ACC "$PRE" $CON $KD -d afterok:$sp --export=ALL a24x/code/read.sbatch)
echo "merge $mg after $nn new man; D30_5k_3k train$tj soup $sp read a31_p5 $rd" | tee -a $L
