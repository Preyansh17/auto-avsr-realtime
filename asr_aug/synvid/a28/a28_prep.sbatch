#!/bin/bash
#SBATCH --job-name=a28_prep
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0:30:00
#SBATCH --output=/scratch/pa2753/synvid/a28/logs/%x_%j.out
# PLAN 7.28 step 0 (CPU): copy Tianyu's decode code (read-only source, md5 logged) into a28/code/tianyu, build pydeps / ctx / his
# n-bests (a28_prep.py), then an import + load test of transformers and Qwen2.5-0.5B (fp16, CPU) inside the usr2 env with pydeps.
# Exit non-zero on any failure so the decodes (afterok) never start. Env: none.
set -eo pipefail
SV=/scratch/pa2753/synvid; X=$SV/a28/code; T=$X/tianyu; mkdir -p $T
D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105/code/hpc/tools_patients_290d35a
cp $D/usr2_eval.py $D/s3d_wfus.py $T/; cp /scratch/th3482/Dysarthric_ASR/runs/s3deliver/code_290d35a/s3d_video.py $T/
chmod u+w $T/*; (cd $T && md5sum usr2_eval.py s3d_wfus.py s3d_video.py | tee $SV/a28/tianyu_md5.txt)
grep -q "^ce0c81c0" $SV/a28/tianyu_md5.txt && grep -q "^4d4b5ad4" $SV/a28/tianyu_md5.txt && grep -q "^bc69c475" $SV/a28/tianyu_md5.txt \
  || { echo "unexpected md5 of the copied code"; exit 3; }
PYTHONNOUSERSITE=1 PYTHONPATH=$SV/a25/pylib DASR_SRC=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105/code/hpc/third_party/dasr_metrics $SV/envs/latentsync/bin/python $X/a28_prep.py
PYTHONNOUSERSITE=1 PYTHONPATH=$SV/a28/pydeps HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $SV/envs/usr2/bin/python - <<'EOF'
import torch, numpy, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
q = "/scratch/pa2753/synvid/models/Qwen2.5-0.5B"
tok = AutoTokenizer.from_pretrained(q); m = AutoModelForCausalLM.from_pretrained(q, torch_dtype=torch.float16)
ids = tok("So what do you want to say.", return_tensors="pt").input_ids
print("import test OK: torch", torch.__version__, "numpy", numpy.__version__, "transformers", transformers.__version__,
      "params", sum(p.numel() for p in m.parameters()), "tokens", ids.shape[1], "torch from", torch.__file__)
assert torch.__version__.startswith("2.4.1") and numpy.__version__ == "1.26.4"
EOF
echo "a28 prep done $(date)"
