#!/bin/bash
#SBATCH --job-name=avsr_eval_best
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

FC_DIR=/scratch/pa2753/experiments/avsr_realtime_lora/lora_all_legal_only_av_j11714048_1782342675
ROI_DIR=/scratch/pa2753/experiments/avsr_realtime_lora/lora_all_legal_only_av_j11706594_1782335882
SP=/home/pa2753/auto-avsr-realtime/spm/spm_unigram_1023.model
LBL=/scratch/pa2753/avsr_realtime/labels/legal_only/patient_retinaface_val_transcript_lengths_seg24s_spm1023.csv

echo "### merge best (facecrop + roi)"
python scripts/merge_lora_ckpt.py --ckpt "$FC_DIR/epoch=15-val_loss=14.7900.ckpt" --out "$FC_DIR/model_lora_merged_best.pth"
python scripts/merge_lora_ckpt.py --ckpt "$ROI_DIR/epoch=14-val_loss=15.0835.ckpt" --out "$ROI_DIR/model_lora_merged_best.pth"

echo "### eval FACECROP-best on facecrop data"
python eval.py --checkpoint "$FC_DIR/model_lora_merged_best.pth" --mode streaming \
  --root-dir /scratch/pa2753/LipVideoData/legal_only_facecrop \
  --test-file "$LBL" --sp-model-path "$SP" --preprocess roi \
  --output-dir /scratch/pa2753/experiments/avsr_realtime/eval/legal_only_facecrop_best

echo "### eval ROI-best on roi data"
python eval.py --checkpoint "$ROI_DIR/model_lora_merged_best.pth" --mode streaming \
  --root-dir /scratch/th3482/LipVideoData/patient_legal298_crops_unseen \
  --test-file "$LBL" --sp-model-path "$SP" --preprocess roi \
  --output-dir /scratch/pa2753/experiments/avsr_realtime/eval/legal_only_roi_best
'
