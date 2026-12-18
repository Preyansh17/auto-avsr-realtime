#!/bin/bash
#SBATCH --job-name=eval_wdwarmup_ll
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48GB
#SBATCH --gres=gpu:1
#SBATCH --partition=l40s_public
#SBATCH --time=3:00:00
#SBATCH --output=/scratch/pa2753/auto-avsr/output/%x_%j.out
#SBATCH --account=torch_pr_39_general
set -euo pipefail
export TMPDIR=/scratch/pa2753/.tmp
export HF_HOME=/scratch/pa2753/hf_cache
export PATH=/scratch/pa2753/envs/simulstream/bin:$PATH
export LD_LIBRARY_PATH=/scratch/pa2753/envs/simulstream/lib:${LD_LIBRARY_PATH:-}
export PYTHONNOUSERSITE=1
EXP=/scratch/pa2753/experiments/whisper_asr

echo "########## convert legal/legacy wdwarmup checkpoints (bit-exact check)"
/scratch/pa2753/envs/whisper_asr/bin/python - <<'PYEOF'
import sys, os, torch
sys.path.insert(0, "/scratch/pa2753/third_party")
from convert_hf_to_openai import convert_tfms_to_openai_whisper, reverse_rename_keys
from transformers import WhisperForConditionalGeneration

for domain in ["legal", "legacy"]:
    for seed in [1, 2, 3]:
        tag = f"splitv1_{domain}_wdwarmup_seed{seed}"
        exp_dir = f"/scratch/pa2753/experiments/whisper_asr/whisper_largev3_specaug_{tag}"
        hf_ckpt = f"{exp_dir}/best"
        out_pt = f"{exp_dir}/openai_format/large-v3-{tag}.pt"
        os.makedirs(f"{exp_dir}/openai_format", exist_ok=True)

        print(f"\n===== converting {tag} =====")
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
        bit_exact = (not key_mismatch) and worst == 0.0 and dtypes == {"torch.float32"}
        print(f"{tag}: key_mismatch={key_mismatch} worst_diff={worst} dtypes={dtypes} bit_exact={bit_exact}")
        if not bit_exact:
            print(f"ABORT: {tag} not bit-exact")
            if os.path.exists(out_pt):
                os.remove(out_pt)
            continue
        print(f"OK -> {out_pt}")
        del hf, sd_hf, sd_new
PYEOF

cd /scratch/pa2753/wse_pkg
for DOMAIN in legal legacy; do
  for SEED in 1 2 3; do
    TAG="splitv1_${DOMAIN}_wdwarmup_seed${SEED}"
    DIR="$EXP/whisper_largev3_specaug_${TAG}"
    CKPT="$DIR/openai_format/large-v3-${TAG}.pt"
    echo "########## streaming eval: ${TAG} (segment=0.6s)"
    if [[ -f "$CKPT" ]]; then
      python -m asr_baselines.whisper_streaming_eval \
        --model-path "$CKPT" \
        --manifest-tsv "$DIR/val_hyps.tsv" \
        --simulstreaming-dir /scratch/pa2753/third_party/SimulStreaming \
        --segment-length 0.6 \
        --out "$DIR/streaming_hyps_seg0.6.tsv"
    else
      echo "SKIP ${TAG}: no converted checkpoint at $CKPT"
    fi
  done
done

echo "Finished at $(date)"
