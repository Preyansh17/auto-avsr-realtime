#!/bin/bash
#SBATCH --job-name=eval_medium
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48GB
#SBATCH --gres=gpu:1
#SBATCH --partition=l40s_public
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/pa2753/auto-avsr/output/%x_%j.out
#SBATCH --account=torch_pr_39_general
set -euo pipefail
export TMPDIR=/scratch/pa2753/.tmp
export HF_HOME=/scratch/pa2753/hf_cache
export PYTHONNOUSERSITE=1

EXP=/scratch/pa2753/experiments/whisper_asr
RUN=whisper_medium_specaug_splitv1_merged_wdwarmup_seed1
DIR="$EXP/$RUN"
OUT_PT="$DIR/openai_format/medium-splitv1_merged_wdwarmup_seed1.pt"
mkdir -p "$DIR/openai_format"

echo "########## convert medium (bit-exact check -- different dims than large-v3)"
HF_CKPT="$DIR/best" OUT_PT="$OUT_PT" /scratch/pa2753/envs/whisper_asr/bin/python - <<'PYEOF'
import sys, os, torch
sys.path.insert(0, "/scratch/pa2753/third_party")
from convert_hf_to_openai import convert_tfms_to_openai_whisper, reverse_rename_keys
from transformers import WhisperForConditionalGeneration

hf_ckpt, out_pt = os.environ["HF_CKPT"], os.environ["OUT_PT"]
convert_tfms_to_openai_whisper(hf_ckpt, out_pt)

hf = WhisperForConditionalGeneration.from_pretrained(hf_ckpt)
sd_hf = {k: v.cpu() for k, v in hf.state_dict().items()}
sd_hf = reverse_rename_keys(sd_hf)
del sd_hf["proj_out.weight"]
sd_hf = {k.replace("model.", "", 1): v for k, v in sd_hf.items()}
sd_new = torch.load(out_pt, map_location="cpu")["model_state_dict"]
key_mismatch = set(sd_hf) != set(sd_new)
worst = max((sd_hf[k] - sd_new[k]).abs().max().item() for k in sd_new if k in sd_hf) if not key_mismatch else float("inf")
dtypes = {str(v.dtype) for v in sd_new.values()}
ok = (not key_mismatch) and worst == 0.0 and dtypes == {"torch.float32"}
n_params = sum(v.numel() for v in sd_new.values())
print(f"medium: key_mismatch={key_mismatch} worst_diff={worst} dtypes={dtypes} bit_exact={ok}")
print(f"medium param count: {n_params/1e6:.0f}M")
if not ok:
    print("ABORT: not bit-exact")
    os.path.exists(out_pt) and os.remove(out_pt)
    sys.exit(1)
PYEOF

export PATH=/scratch/pa2753/envs/simulstream/bin:$PATH
export LD_LIBRARY_PATH=/scratch/pa2753/envs/simulstream/lib:${LD_LIBRARY_PATH:-}
cd /scratch/pa2753/wse_pkg
for CFG in "1.2 18" "0.6 25"; do
  set -- $CFG
  SEG=$1; FT=$2
  echo "########## medium segment=${SEG}s frame_threshold=${FT}"
  python -m asr_baselines.whisper_streaming_eval \
    --model-path "$OUT_PT" \
    --manifest-tsv "$DIR/val_hyps.tsv" \
    --simulstreaming-dir /scratch/pa2753/third_party/SimulStreaming \
    --segment-length "$SEG" \
    --frame-threshold "$FT" \
    --out "$DIR/streaming_hyps_seg${SEG}_ft${FT}.tsv"
done

echo "Finished at $(date)"
