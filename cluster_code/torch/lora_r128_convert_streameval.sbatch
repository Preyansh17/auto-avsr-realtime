#!/bin/bash
#SBATCH --job-name=w_lora_convstream
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64GB
#SBATCH --gres=gpu:1
#SBATCH --partition=l40s_public
#SBATCH --time=1:30:00
#SBATCH --output=/scratch/pa2753/auto-avsr/output/%x_%j.out
#SBATCH --account=torch_pr_39_general
set -euo pipefail
export TMPDIR=/scratch/pa2753/.tmp
export HF_HOME=/scratch/pa2753/hf_cache
export PYTHONNOUSERSITE=1
TAG=splitv1_merged_lora_r128_lr1e4_seed1
DIR=/scratch/pa2753/experiments/whisper_asr/whisper_largev3_specaug_${TAG}
OUT_PT=$DIR/openai_format/large-v3-${TAG}.pt
mkdir -p "$DIR/openai_format"

echo "########## CONVERT (bit-exact) ##########"
/scratch/pa2753/envs/whisper_asr/bin/python - "$DIR/best" "$OUT_PT" <<"PYEOF"
import sys, os, torch
sys.path.insert(0, "/scratch/pa2753/third_party")
from convert_hf_to_openai import convert_tfms_to_openai_whisper, reverse_rename_keys
from transformers import WhisperForConditionalGeneration
hf_ckpt, out_pt = sys.argv[1], sys.argv[2]
convert_tfms_to_openai_whisper(hf_ckpt, out_pt)
hf = WhisperForConditionalGeneration.from_pretrained(hf_ckpt)
sd_hf = {k: v.cpu() for k, v in hf.state_dict().items()}
sd_hf = reverse_rename_keys(sd_hf); del sd_hf["proj_out.weight"]
sd_hf = {k.replace("model.", "", 1): v for k, v in sd_hf.items()}
sd_new = torch.load(out_pt, map_location="cpu")["model_state_dict"]
key_mismatch = set(sd_hf) != set(sd_new)
worst = max((sd_hf[k]-sd_new[k]).abs().max().item() for k in sd_new if k in sd_hf) if not key_mismatch else float("inf")
dtypes = {str(v.dtype) for v in sd_new.values()}
bit_exact = (not key_mismatch) and worst == 0.0 and dtypes == {"torch.float32"}
print(f"key_mismatch={key_mismatch} worst_diff={worst} dtypes={dtypes} bit_exact={bit_exact}")
if not bit_exact:
    os.remove(out_pt); raise SystemExit("ABORT: not bit-exact")
PYEOF

echo "########## STREAMING EVAL merged test40 (seg1.2 ft18) ##########"
export PATH=/scratch/pa2753/envs/simulstream/bin:$PATH
export LD_LIBRARY_PATH=/scratch/pa2753/envs/simulstream/lib:${LD_LIBRARY_PATH:-}
cd /scratch/pa2753/wse_pkg
/scratch/pa2753/envs/simulstream/bin/python -m asr_baselines.whisper_streaming_eval \
  --model-path "$OUT_PT" \
  --manifest-tsv /scratch/pa2753/wse_pkg/merged_test_manifest.tsv \
  --simulstreaming-dir /scratch/pa2753/third_party/SimulStreaming \
  --segment-length 1.2 --frame-threshold 18 \
  --out "$DIR/streaming_hyps_seg1.2_ft18.tsv"
echo "Finished at $(date)"
