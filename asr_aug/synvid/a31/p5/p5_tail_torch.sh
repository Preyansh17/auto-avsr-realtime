#!/bin/bash
# PLAN 7.31.8g: whole P5 tail on Torch for chunks c14-c27 (BigPurple queue est. 2026-12-16): 4 retry batches (p5_retry.sbatch, general +
# tandon twins) -> per-chunk CPU post job a31p5_man_cNN (p5_post.sbatch; afterok on either twin of its batch) -> merge -> D30_5k_3k
# (4 seeds + soup + read a31_p5). LP stays on BigPurple via a31/lp_relay.sh after the merge.
set -euo pipefail
SV=/scratch/pa2753/synvid; P=$SV/a31/p5; L=$P/launch_log.txt; PY=$SV/envs/usr2/bin/python; ACC=torch_pr_39_general
PRE="--comment=preemption=yes;requeue=true"; CON="--constraint=a100|h100|h200"; KD="--kill-on-invalid-dep=yes"
echo "$(date) 7.31.8g Torch tail for c14-c27" >> $L
for k in $(seq 14 27); do f=$P/gen_c$k/check.jsonl; [ "$(wc -l < $f)" -ge 100 ] || { echo "c$k check.jsonl short"; exit 2; }; done
mans=""
for B in "c14 c15 c16 c17" "c18 c19 c20 c21" "c22 c23 c24" "c25 c26 c27"; do
  nm=a31p5_rt_$(echo $B | cut -d' ' -f1)
  ga=$(CHS="$B" sbatch --parsable -J $nm -A $ACC "$PRE" $CON --requeue --output=$SV/a31/logs/%x_%j.out --export=ALL $P/p5_retry.sbatch)
  gb=$(CHS="$B" sbatch --parsable -J $nm -A torch_pr_39_tandon_advanced --partition=a100_tandon,h100_tandon,h200_tandon --output=$SV/a31/logs/%x_%j.out --export=ALL $P/p5_retry.sbatch)
  for c in $B; do
    m=$(env A21_ITEMS=$P/items_${c}_v7 A21_G=$P/gen_$c CH=$c sbatch --parsable --dependency="afterok:$ga?afterok:$gb" -J a31p5_man_$c -A $ACC "$PRE" --output=$SV/a31/logs/%x_%j.out --export=ALL $P/p5_post.sbatch)
    mans="$mans:$m"
  done
  echo "batch [$B] retry A $ga B $gb" | tee -a $L
done
nd=$(ls $SV/a21/man/xg_v7p5_c*.jsonl | wc -l); nn=$(echo "$mans" | tr ':' '\n' | grep -c .)
[ $((nd + nn)) = 38 ] || { echo "manifests $nd + post $nn != 38"; exit 2; }
mg=$(sbatch --parsable $KD --dependency=afterok$mans --job-name=a31p5_merge --account=$ACC "$PRE" --cpus-per-task=1 --mem=4G --time=0:10:00 --output=$SV/a31/logs/%x_%j.out --wrap="$PY $SV/a31/code/p5_merge.py")
cd $SV; tj=""
for s in 1 3 7 42; do j=$(sbatch --parsable -A $ACC "$PRE" $CON $KD -t 6:00:00 -d afterok:$mg -J a31p5_D30_5k_3k_s$s --export=ALL,ARM=D30_5k_3k,SEED=$s,TRAINER=d,LR=2e-5,UPDATES=3000,WARMUP=100,EVAL_EVERY=100,SHARE=0.30,SYN=$SV/a25/man/x5k_v7.jsonl,SYN_END=0,FREEZE=none,PHOTO=on a24x/code/t.sbatch); tj="$tj:$j"; done
sp=$(sbatch --parsable -A $ACC "$PRE" $CON $KD -d afterok$tj -J a31p5_D30_5k_3k_soup --export=ALL,ARM=D30_5k_3k,SEEDS="1 3 7 42",NAME=soup,ALPHAS=0.75 a24x/code/soup.sbatch)
rd=$(TAG=a31_p5 sbatch --parsable -A $ACC "$PRE" $CON $KD -d afterok:$sp --export=ALL a24x/code/read.sbatch)
echo "post$mans; merge $mg; D30_5k_3k train$tj soup $sp read a31_p5 $rd" | tee -a $L
