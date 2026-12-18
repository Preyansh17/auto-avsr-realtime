import transformers, huggingface_hub, tokenizers, torch
print("transformers", transformers.__version__, "hub", huggingface_hub.__version__, "tokenizers", tokenizers.__version__, "torch", torch.__version__)
from transformers.models.higgs_audio_v2 import HiggsAudioV2ForConditionalGeneration
from transformers import AutoProcessor
print("HIGGS_IMPORT_OK")
import inspect, transformers.models.higgs_audio_v2 as m, os
d=os.path.dirname(m.__file__); print("module dir", d)
