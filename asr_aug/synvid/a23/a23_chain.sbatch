#!/bin/bash
#SBATCH --job-name=a23_chain
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/pa2753/synvid/a23/logs/%x_%j.out
# A23 (PLAN 7.23): word-count prior chain + test scorer (a23_chain.py). env PREDS (space-separated name=path list; first in-home
# file = baseline), TAG (output name), optional DTYPE (bf16 default), COV, FITS.
set -eo pipefail
SV=/scratch/pa2753/synvid; A=$SV/a23; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export PYTHONNOUSERSITE=1 DASR_SRC=$D/code/hpc/third_party/dasr_metrics HF_HUB_OFFLINE=1; export PYTHONPATH=/scratch/pa2753/synvid/a25/pylib
nvidia-smi --query-gpu=name --format=csv,noheader
$SV/envs/latentsync/bin/python $A/code/a23_chain.py --tag ${TAG:?} --dtype ${DTYPE:-bf16} \
  --cov ${COV:-$A/cov/covariates.json} --fits ${FITS:-$A/cov/fits.json} ${LM:+--lm $LM} ${LMCACHE:+--lm-cache $LMCACHE} --preds ${PREDS:?}
echo CHAIN DONE
