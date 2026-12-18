#!/bin/bash
# Own Higgs-capable env (pins from th3482 setup_env.sbatch: torch 2.8.0, transformers 5.12.1).
set -uo pipefail
ENV=/scratch/pa2753/envs/higgs_gen
[ -x $ENV/bin/python ] || /usr/bin/python3.12 -m venv $ENV
PIP="$ENV/bin/pip install --quiet --retries 15 --timeout 120 --resume-retries 30"
for attempt in 1 2 3 4 5 6; do
  echo "attempt $attempt"
  $PIP --upgrade pip &&   $PIP torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple &&   $PIP transformers==5.12.1 huggingface-hub==1.21.0 tokenizers==0.22.2 accelerate librosa soundfile numpy scipy sentencepiece tqdm pyyaml safetensors pandas && break
  sleep 20
done
$ENV/bin/python -c "import torch,transformers;print(\"ENV_OK\",torch.__version__,transformers.__version__)"
