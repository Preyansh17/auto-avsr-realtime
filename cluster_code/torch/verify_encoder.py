import torch
import sys
sys.path.insert(0, "/scratch/pa2753/third_party/SimulStreaming")
from simulstreaming.whisper.simul_whisper.whisper import load_model as load_oa_model
from simulstreaming.whisper.simul_whisper.whisper.audio import log_mel_spectrogram, load_audio, N_SAMPLES, pad_or_trim
from transformers import WhisperForConditionalGeneration, WhisperFeatureExtractor
import soundfile as sf

wav_path = "/scratch/pa2753/experiments/whisper_asr/smoke_test_clip.wav"
ckpt_dir = "/scratch/pa2753/experiments/whisper_asr/whisper_largev3_specaug_3way_full_seed1/best"

# Shared mel input (HF feature extractor, known correct)
fe = WhisperFeatureExtractor.from_pretrained(ckpt_dir)
wav_np, sr = sf.read(wav_path)
mel = fe(wav_np, sampling_rate=sr, return_tensors="pt").input_features  # [1, 128, 3000]

# HF encoder forward
hf = WhisperForConditionalGeneration.from_pretrained(ckpt_dir)
hf.eval()
with torch.no_grad():
    hf_enc_out = hf.model.encoder(mel).last_hidden_state
print(flush=True) if False else print("HF encoder out: shape", hf_enc_out.shape, "mean", hf_enc_out.mean().item(), "std", hf_enc_out.std().item())

# OpenAI-format encoder forward (same mel input, cast to match)
oa = load_oa_model(
    name="/scratch/pa2753/experiments/whisper_asr/whisper_largev3_specaug_3way_full_seed1/openai_format/large-v3-patient-ft.pt",
    download_root="/scratch/pa2753/experiments/whisper_asr/whisper_largev3_specaug_3way_full_seed1/openai_format",
    device="cpu",
)
oa.eval()
with torch.no_grad():
    oa_enc_out = oa.encoder(mel.float())
print(flush=True) if False else print("OpenAI encoder out: shape", oa_enc_out.shape, "mean", oa_enc_out.mean().item(), "std", oa_enc_out.std().item())

diff = (hf_enc_out - oa_enc_out).abs()
print(flush=True) if False else print("encoder output diff: max", diff.max().item(), "mean", diff.mean().item())

# Now decode from the OA encoder output using OA decoder, greedy, few tokens, print top tokens at each step
from simulstreaming.whisper.simul_whisper.whisper.tokenizer import get_tokenizer
tok = get_tokenizer(multilingual=True, language="en", task="transcribe")
sot_seq = list(tok.sot_sequence) + [tok.no_timestamps]
tokens = torch.tensor([sot_seq])
with torch.no_grad():
    logits = oa.decoder(tokens, oa_enc_out)
print(flush=True) if False else print("decoder logits shape:", logits.shape)
top5 = torch.topk(logits[0, -1], 5)
print(flush=True) if False else print("top5 next-token logits:", top5.values.tolist())
print(flush=True) if False else print("top5 next-token ids:", top5.indices.tolist())
print(flush=True) if False else print("top5 decoded:", [tok.decode([i]) for i in top5.indices.tolist()])
