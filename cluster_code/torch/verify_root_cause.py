import sys, torch, soundfile as sf
sys.path.insert(0, "/scratch/pa2753/third_party/SimulStreaming")
sys.path.insert(0, "/scratch/pa2753/third_party")

WAV = "/scratch/pa2753/experiments/whisper_asr/smoke_test_clip.wav"
HF_CKPT = "/scratch/pa2753/experiments/whisper_asr/whisper_largev3_specaug_3way_full_seed1/best"
OA_CKPT = "/scratch/pa2753/experiments/whisper_asr/whisper_largev3_specaug_3way_full_seed1/openai_format/large-v3-patient-ft.pt"
DEV = "cuda" if torch.cuda.is_available() else "cpu"

import transformers
print("transformers version:", transformers.__version__, flush=True)

# ---- A) HF decode in THIS env (transformers v5) ----
from transformers import WhisperForConditionalGeneration, WhisperProcessor
proc = WhisperProcessor.from_pretrained(HF_CKPT)
hf = WhisperForConditionalGeneration.from_pretrained(HF_CKPT)
print("A) HF loaded dtype:", next(hf.parameters()).dtype, flush=True)
hf = hf.to(DEV).eval()
wav_np, sr = sf.read(WAV)
feats = proc(wav_np, sampling_rate=sr, return_tensors="pt").input_features.to(DEV, next(hf.parameters()).dtype)
with torch.no_grad():
    ids = hf.generate(feats, language="en", task="transcribe")
print("A) HF-v5 decode:", repr(proc.batch_decode(ids, skip_special_tokens=True)[0]), flush=True)

# ---- B) stock openai-whisper + converted ckpt (same code as vendored, offline) ----
import whisper
print("B) stock whisper from:", whisper.__file__, flush=True)
m = whisper.load_model(OA_CKPT, device=DEV)
audio_np, _sr = sf.read(WAV, dtype="float32")
assert _sr == 16000, _sr
audio = whisper.pad_or_trim(torch.from_numpy(audio_np))
mel = whisper.log_mel_spectrogram(audio, n_mels=m.dims.n_mels).to(DEV)
res = whisper.decode(m, mel, whisper.DecodingOptions(language="en", task="transcribe", fp16=False, without_timestamps=True))
print("B) stock-whisper decode of converted ckpt:", repr(res.text), flush=True)

# ---- C) exhaustive tensor comparison: HF-loaded (renamed) vs converted ckpt ----
from convert_hf_to_openai import reverse_rename_keys
sd_hf = {k: v.cpu() for k, v in hf.state_dict().items()}
sd_hf = reverse_rename_keys(sd_hf)
if "proj_out.weight" in sd_hf:
    del sd_hf["proj_out.weight"]
sd_hf = {k.replace("model.", "", 1): v for k, v in sd_hf.items()}
sd_oa = torch.load(OA_CKPT, map_location="cpu")["model_state_dict"]
hf_keys, oa_keys = set(sd_hf), set(sd_oa)
print("C) keys only in HF-renamed:", sorted(hf_keys - oa_keys)[:20], flush=True)
print("C) keys only in converted:", sorted(oa_keys - hf_keys)[:20], flush=True)
worst = []
for k in sorted(hf_keys & oa_keys):
    d = (sd_hf[k].float() - sd_oa[k].float()).abs().max().item()
    worst.append((d, k))
worst.sort(key=lambda t: -t[0])
print("C) 15 worst tensors by max abs diff:")
for d, k in worst[:15]:
    print(f"   {d:.6f}  {k}")
print("C) num tensors with max diff > 0.01:", sum(1 for d, _ in worst if d > 0.01), flush=True)
