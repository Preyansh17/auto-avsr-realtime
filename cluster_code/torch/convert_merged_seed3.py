import sys, torch
sys.path.insert(0, "/scratch/pa2753/third_party")
HF_CKPT = "/scratch/pa2753/experiments/whisper_asr/whisper_largev3_specaug_3way_merged_seed3/best"
OUT_DIR = "/scratch/pa2753/experiments/whisper_asr/whisper_largev3_specaug_3way_merged_seed3/openai_format"
OUT_PT = OUT_DIR + "/large-v3-patient-ft-merged-s3.pt"
import os
os.makedirs(OUT_DIR, exist_ok=True)

from convert_hf_to_openai import convert_tfms_to_openai_whisper, reverse_rename_keys
convert_tfms_to_openai_whisper(HF_CKPT, OUT_PT)

from transformers import WhisperForConditionalGeneration
hf = WhisperForConditionalGeneration.from_pretrained(HF_CKPT)
sd_hf = {k: v.cpu() for k, v in hf.state_dict().items()}
sd_hf = reverse_rename_keys(sd_hf)
del sd_hf["proj_out.weight"]
sd_hf = {k.replace("model.", "", 1): v for k, v in sd_hf.items()}
sd_new = torch.load(OUT_PT, map_location="cpu")["model_state_dict"]
worst = max((sd_hf[k] - sd_new[k]).abs().max().item() for k in sd_new)
dtypes = {str(v.dtype) for v in sd_new.values()}
print("bit-exact check: worst max-abs-diff =", worst, "dtypes =", dtypes)
assert worst == 0.0 and dtypes == {"torch.float32"}, "CONVERSION NOT BIT-EXACT, ABORT"
print("conversion verified bit-exact fp32:", OUT_PT)
