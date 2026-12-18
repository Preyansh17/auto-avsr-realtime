#!/bin/bash
set -uo pipefail
P=/scratch/pa2753/envs/nemo_asr/bin
SITE=/scratch/pa2753/higgs_site
rm -rf $SITE
$P/pip install --quiet --retries 10 --timeout 60 --target $SITE --no-deps transformers==5.12.1 huggingface-hub==1.21.0 tokenizers==0.22.2
echo "--- installed:"; ls $SITE | head -12
PYTHONPATH=$SITE $P - <<PY 2>&1 | grep -vE "Warning|warn|NeMo W" | tail -15
import transformers, huggingface_hub, tokenizers, torch
print("transformers", transformers.__version__, "hub", huggingface_hub.__version__, "tokenizers", tokenizers.__version__, "torch", torch.__version__)
from transformers.models.higgs_audio_v2 import HiggsAudioV2ForConditionalGeneration
from transformers import AutoProcessor
print("HIGGS_IMPORT_OK")
PY
