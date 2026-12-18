import sys, torch, soundfile as sf
sys.path.insert(0, "/scratch/pa2753/third_party")

WAV = "/scratch/pa2753/experiments/whisper_asr/smoke_test_clip.wav"
HF_CKPT = "/scratch/pa2753/experiments/whisper_asr/whisper_largev3_specaug_3way_full_seed1/best"
OLD_PT = "/scratch/pa2753/experiments/whisper_asr/whisper_largev3_specaug_3way_full_seed1/openai_format/large-v3-patient-ft.pt"
NEW_PT = "/scratch/pa2753/experiments/whisper_asr/whisper_largev3_specaug_3way_full_seed1/openai_format/large-v3-patient-ft-v2.pt"
DEV = "cuda" if torch.cuda.is_available() else "cpu"

# 1) fresh conversion in this env
from convert_hf_to_openai import convert_tfms_to_openai_whisper, reverse_rename_keys
convert_tfms_to_openai_whisper(HF_CKPT, NEW_PT)
print("1) reconverted ->", NEW_PT, flush=True)

# 2) bit-exactness: NEW_PT vs fresh HF load
from transformers import WhisperForConditionalGeneration, WhisperProcessor
hf = WhisperForConditionalGeneration.from_pretrained(HF_CKPT)
sd_hf = {k: v.cpu() for k, v in hf.state_dict().items()}
sd_hf = reverse_rename_keys(sd_hf)
del sd_hf["proj_out.weight"]
sd_hf = {k.replace("model.", "", 1): v for k, v in sd_hf.items()}
sd_new = torch.load(NEW_PT, map_location="cpu")["model_state_dict"]
worst = max(((sd_hf[k] - sd_new[k]).abs().max().item(), k) for k in sd_new)
print("2) NEW vs HF worst tensor:", worst, flush=True)

# 3) NEW vs OLD ckpt
sd_old = torch.load(OLD_PT, map_location="cpu")["model_state_dict"]
diffs = sorted((( (sd_new[k].float()-sd_old[k].float()).abs().max().item()), k) for k in sd_new)
print("3) NEW vs OLD worst 5:")
for d, k in diffs[-5:]:
    print(f"   {d:.6f}  {k}")
n_bad = sum(1 for d, _ in diffs if d > 0)
print("3) tensors differing at all NEW vs OLD:", n_bad, "/", len(diffs), flush=True)
del sd_hf, sd_new, sd_old

# 4) stock whisper decode with NEW ckpt
import whisper
m = whisper.load_model(NEW_PT, device=DEV)
audio_np, _sr = sf.read(WAV, dtype="float32")
audio = whisper.pad_or_trim(torch.from_numpy(audio_np))
mel = whisper.log_mel_spectrogram(audio, n_mels=m.dims.n_mels).to(DEV)
res = whisper.decode(m, mel, whisper.DecodingOptions(language="en", task="transcribe", fp16=False, without_timestamps=True))
print("4) stock-whisper decode of NEW ckpt:", repr(res.text), flush=True)
del m
torch.cuda.empty_cache() if DEV == "cuda" else None

# 5) sensitivity control: bf16-roundtrip HF weights, then generate
proc = WhisperProcessor.from_pretrained(HF_CKPT)
with torch.no_grad():
    for p in hf.parameters():
        p.data = p.data.to(torch.bfloat16).to(torch.float32)
hf = hf.to(DEV).eval()
wav_np, sr = sf.read(WAV)
feats = proc(wav_np, sampling_rate=sr, return_tensors="pt").input_features.to(DEV)
with torch.no_grad():
    ids = hf.generate(feats, language="en", task="transcribe")
print("5) HF decode after bf16 weight roundtrip:", repr(proc.batch_decode(ids, skip_special_tokens=True)[0]), flush=True)
