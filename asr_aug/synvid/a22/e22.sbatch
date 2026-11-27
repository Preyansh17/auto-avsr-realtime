#!/bin/bash
#SBATCH --job-name=a22_e
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/pa2753/synvid/a22/logs/%x_%j.out
# PLAN 7.22 E: v1.8 chain re-rank on T0 soup a0.75 (stores chosen hypotheses), then the word-class error analysis.
set -eo pipefail
SV=/scratch/pa2753/synvid; A=$SV/a25; O=$SV/a22/e; mkdir -p $O; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export PYTHONNOUSERSITE=1 DASR_SRC=$D/code/hpc/third_party/dasr_metrics HF_HUB_OFFLINE=1 PYTHONPATH=$A/pylib
PY=$SV/envs/latentsync/bin/python; P=$A/runs/T0/soup/a0.75/evaluation/a20_home.predictions.json
nvidia-smi --query-gpu=name --format=csv,noheader
[ -f $O/chain_T0.json ] || $PY $SV/a22/code/e22_chain.py --lm $SV/models/Qwen2.5-0.5B --dtype bf16 \
  --manifest /scratch/th3482/Dysarthric_ASR/data/patients/splits/semg3_rcv_20261109_v1/roles/dc_home_all.jsonl \
  --out $O/chain_T0.json --preds $P
$PY $SV/a22/code/e22.py --chain $O/chain_T0.json --out $O/e22.json --listing $O/listing.txt \
  --freq $SV/t2m2/text/dd_pool.jsonl --cmudict $HOME/nltk_data/corpora/cmudict/cmudict
echo E22 DONE
