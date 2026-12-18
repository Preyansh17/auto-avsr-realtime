import sys, torch
import torch.nn.functional as F
import soundfile as sf
sys.path.insert(0, "/scratch/pa2753/third_party/SimulStreaming")

WAV = "/scratch/pa2753/experiments/whisper_asr/smoke_test_clip.wav"
HF_CKPT = "/scratch/pa2753/experiments/whisper_asr/whisper_largev3_specaug_3way_full_seed1/best"
OA_CKPT = "/scratch/pa2753/experiments/whisper_asr/whisper_largev3_specaug_3way_full_seed1/openai_format/large-v3-patient-ft.pt"
DEV = "cuda" if torch.cuda.is_available() else "cpu"

from transformers import WhisperForConditionalGeneration, WhisperFeatureExtractor
fe = WhisperFeatureExtractor.from_pretrained(HF_CKPT)
wav_np, sr = sf.read(WAV)
mel = fe(wav_np, sampling_rate=sr, return_tensors="pt").input_features.to(DEV)

hf = WhisperForConditionalGeneration.from_pretrained(HF_CKPT).to(DEV).eval()
with torch.no_grad():
    out = hf.model.encoder(mel, output_hidden_states=True)
hs = out.hidden_states  # [0]=embed stage, [i]=after layer i (pre final ln)
print("HF hidden_states count:", len(hs), flush=True)

from simulstreaming.whisper.simul_whisper.whisper import load_model as load_oa_model
oa = load_oa_model(name=OA_CKPT, device=DEV)
oa.eval()
e = oa.encoder
with torch.no_grad():
    x0 = F.gelu(e.conv1(mel))
    x0 = F.gelu(e.conv2(x0))
    x0 = x0.permute(0, 2, 1)
    x0 = x0 + e.positional_embedding[: x0.shape[1], :]
    final, layer_results = e.forward(mel, return_layer_results=True)

def rep(name, a, b):
    d = (a - b).abs()
    print(f"{name}: max {d.max().item():.6f}  mean {d.mean().item():.6f}  (ref std {b.std().item():.4f})", flush=True)

rep("embed stage (conv+pos)", x0, hs[0])
for i in range(len(layer_results)):
    rep(f"block {i:2d}", layer_results[i], hs[i + 1])
with torch.no_grad():
    hf_last = out.last_hidden_state
rep("final (post ln)", final, hf_last)
