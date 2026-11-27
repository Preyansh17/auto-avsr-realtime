#!/bin/bash
# PLAN 7.22 D stage 1 on Torch (run from /scratch/pa2753/synvid/a22 on the login node). Arms (7.22.2 + 7.22.3/7.22.4
# amendments; pools from g_merge.py, generator GEN picked by B):
#   D30_532      SYN x532_GEN,  share 0.30                           (diversity control)
#   D30_1k2      SYN x1200_GEN, share 0.30                           (PRIMARY: D30_1k2 - T0, soup a0.75 + chain)
#   D10_1k2      SYN x1200_GEN, share 0.10
#   DC_1k2       SYN x1200_GEN, real only for updates 0-499, share ramps 0 -> 0.30 over 500-1000
#   D30_1k2_dbn  SYN x1200_GEN, share 0.30, BN running stats from real clips only
# Seeds 1/3/7/42 (a22/code/d_t.sbatch) -> soup per arm (a25_soup.sbatch) -> one Qwen chain over every in-home prediction
# file (a25_chain.sbatch, OUT a25/chain_a25_d22.json, read by a25_score.py's chain_a25*.json glob).
# env DEP = job id the trainings wait for (the G merge). Job ids -> a22/jobs.txt.
set -euo pipefail
SV=/scratch/pa2753/synvid; A=$SV/a25; G=$SV/a22; GEN=${GEN:?}; DEP=${DEP:-}
ACC=${ACC:-torch_pr_39_general}; PRE="--comment=preemption=yes;requeue=true"
D=""; [ -n "$DEP" ] && D="--dependency=afterok:$DEP"
declare -A SYNF=([D30_532]=x532 [D30_1k2]=x1200 [D10_1k2]=x1200 [DC_1k2]=x1200 [D30_1k2_dbn]=x1200)
declare -A SH=([D30_532]=0.30 [D30_1k2]=0.30 [D10_1k2]=0.10 [DC_1k2]=0.30 [D30_1k2_dbn]=0.30)
declare -A ST=([D30_532]=0 [D30_1k2]=0 [D10_1k2]=0 [DC_1k2]=500 [D30_1k2_dbn]=0)
declare -A RP=([D30_532]=0 [D30_1k2]=0 [D10_1k2]=0 [DC_1k2]=1 [D30_1k2_dbn]=0)
declare -A BN=([D30_532]=0 [D30_1k2]=0 [D10_1k2]=0 [DC_1k2]=0 [D30_1k2_dbn]=1)
mkdir -p $A/logs; soups=""; P=$A/chain_a25_d22_preds.txt; : > $P
for arm in D30_532 D30_1k2 D10_1k2 DC_1k2 D30_1k2_dbn; do
  [ -e $A/runs/$arm ] && { echo "run dir $A/runs/$arm exists"; exit 2; }
  ts=""
  for s in 1 3 7 42; do
    j=$(sbatch --parsable $D --job-name=a22_${arm}_s$s --account=$ACC "$PRE" --constraint="a100|h100|h200|l40s" \
        --output=$A/logs/%x_%j.out --export=ALL,ARM=$arm,SEED=$s,SYN=$A/man/${SYNF[$arm]}_$GEN.jsonl,SHARE=${SH[$arm]},START=${ST[$arm]},RAMP=${RP[$arm]},DBN=${BN[$arm]} \
        $G/code/d_t.sbatch < /dev/null); ts="$ts:$j"
    echo "$A/runs/$arm/seed$s/a0.75/evaluation/a20_home.predictions.json" >> $P
  done
  sp=$(sbatch --parsable --dependency=afterok$ts --job-name=a22_${arm}_soup --account=$ACC "$PRE" --constraint="a100|h100|h200|l40s" \
       --output=$A/logs/%x_%j.out --export=ALL,ARM=$arm $A/code/a25_soup.sbatch < /dev/null); soups="$soups:$sp"
  for a in 0.75 1.0; do echo "$A/runs/$arm/soup/a$a/evaluation/a20_home.predictions.json" >> $P; done
  echo "$arm trainings ${ts//:/ } soup $sp" | tee -a $G/jobs.txt
done
ch=$(sbatch --parsable --dependency=afterok$soups --account=$ACC "$PRE" --constraint="a100|h100|h200|l40s" \
     --export=ALL,PREDS_FILE=$P,OUT=$A/chain_a25_d22.json $A/code/a25_chain.sbatch < /dev/null)
echo "D chain $ch (GEN=$GEN, after soups${soups//:/ })" | tee -a $G/jobs.txt
