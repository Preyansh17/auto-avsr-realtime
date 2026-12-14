#!/bin/bash
#SBATCH --job-name=a32_s8d_train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch/pa2753/synvid/a32/logs/%x_%j.out
# PLAN 8.4.3 S8d (copy of a26/s8c_train.sbatch, paths a32/d/s8d). Original: PLAN 7.26 G1 (S8c): preprocess the corrected-crop clips (latents + text conditions, LTX trainer preprocess.py, skipped
# when done), check the yaml differs from a24/s8/s8_iphone.yaml only in data root / dataset / output / resume, train.
set -eo pipefail
SV=/scratch/pa2753/synvid; O=$SV/a32/d/s8d; PY=$SV/envs/ltx/bin/python; T=$SV/ext/LTX-2/packages/ltx-trainer
export C_INCLUDE_PATH=$SV/envs/uvpython/cpython-3.12.15-linux-x86_64-gnu/include/python3.12${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}
export PYTHONNOUSERSITE=1 HF_HOME=/scratch/pa2753/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
Y=$($PY $SV/a32/code/d/s8d_cfg.py)
$PY - $Y $SV/a24/s8/s8_iphone.yaml <<'PYX'
import sys, yaml
a, b = (yaml.safe_load(open(p)) for p in sys.argv[1:3])
def flat(d, p=""):
    return {k2: v2 for k, v in d.items() for k2, v2 in (flat(v, f"{p}{k}.").items() if isinstance(v, dict) else [(f"{p}{k}", v)])}
fa, fb = flat(a), flat(b); diff = sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))
ok = {"training_strategy.data.preprocessed_data_root", "training_strategy.data.dataset_file", "output_dir", "checkpoints.load_checkpoint"}
print("yaml diff vs s8_iphone (S8d):", diff); assert set(diff) <= ok, diff
PYX
cd $T
N=$(wc -l < $O/dataset_s8d.jsonl); D=$( (ls $O/pre/latents/clips 2>/dev/null || true) | wc -l)
[ "$D" -lt "$N" ] && LD_LIBRARY_PATH=$SV/envs/latentsync/lib $PY scripts/preprocess.py $Y
D=$(ls $O/pre/latents/clips | wc -l); [ "$D" -eq "$N" ] || { echo "preprocess: $D of $N latents"; exit 2; }
$PY scripts/train.py $Y
ls -la $O/train/checkpoints | tail -6
