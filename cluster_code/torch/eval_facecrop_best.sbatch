#!/bin/bash
#SBATCH --job-name=avsr_fc_best
#SBATCH --nodes=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=16GB
#SBATCH --time=1:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=/scratch/pa2753/auto-avsr/output/%x_%j.out
#SBATCH --error=/scratch/pa2753/auto-avsr/output/%x_%j.err
#SBATCH --account=torch_pr_39_tandon_advanced
set -euo pipefail
singularity exec --nv \
  --overlay /scratch/pa2753/avsr/avsr.ext3:ro \
  --writable-tmpfs /share/apps/images/cuda12.3.2-cudnn9.0.0-ubuntu-22.04.4.sif \
  /bin/bash -lc '
set -euo pipefail
source /ext3/env.sh
conda activate avsr_realtime
export SSL_CERT_FILE=/home/pa2753/auto-avsr-realtime/cacert.pem
cd /home/pa2753/auto-avsr-realtime

FC2850=/scratch/pa2753/experiments/avsr_realtime_lora/lora_all_facecrop_legal_1782719068
FC5700=/scratch/pa2753/experiments/avsr_realtime_lora/lora_all_facecrop_legal_1782720402
SP=/home/pa2753/auto-avsr-realtime/spm/spm_unigram_1023.model
LBL=/scratch/pa2753/avsr_realtime/labels/legal_only/patient_retinaface_val_transcript_lengths_seg24s_spm1023.csv
DATA=/scratch/pa2753/LipVideoData/legal_only_facecrop

echo "### merge best epochs"
python scripts/merge_lora_ckpt.py --ckpt "$FC2850/epoch=12-val_loss=14.2776.ckpt" --out "$FC2850/model_lora_merged_best.pth"
python scripts/merge_lora_ckpt.py --ckpt "$FC5700/epoch=14-val_loss=13.7226.ckpt" --out "$FC5700/model_lora_merged_best.pth"

echo "### eval 2850-best"
python eval.py --checkpoint "$FC2850/model_lora_merged_best.pth" --mode streaming \
  --root-dir "$DATA" --test-file "$LBL" --sp-model-path "$SP" --preprocess roi \
  --output-dir /scratch/pa2753/experiments/avsr_realtime/eval/facecrop_2850_best

echo "### eval 5700-best"
python eval.py --checkpoint "$FC5700/model_lora_merged_best.pth" --mode streaming \
  --root-dir "$DATA" --test-file "$LBL" --sp-model-path "$SP" --preprocess roi \
  --output-dir /scratch/pa2753/experiments/avsr_realtime/eval/facecrop_5700_best
'
