#!/bin/bash
#SBATCH --job-name=a23_crop
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/pa2753/synvid/a23/logs/a23_crop_%j.out
# A23 test 3 crop-edge diagnostic + covariates/fits (CPU only; counts only). Outputs: /scratch/pa2753/synvid/a23/cov/{covariates,fits,crop_check}.json
# Same python env as a23_chain (latentsync + a25 pylib + DASR_SRC) because the word counts use the scorer's normaliser (s3d_lmrescore.norm).
set -eo pipefail
SV=/scratch/pa2753/synvid; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export PYTHONNOUSERSITE=1 DASR_SRC=$D/code/hpc/third_party/dasr_metrics HF_HUB_OFFLINE=1; export PYTHONPATH=$SV/a25/pylib
$SV/envs/latentsync/bin/python $SV/a23/code/a23_crop.py
echo CROP DONE
