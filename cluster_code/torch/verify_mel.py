import torch
import sys
sys.path.insert(0, "/scratch/pa2753/third_party/SimulStreaming")
from simulstreaming.whisper.simul_whisper.whisper.audio import log_mel_spectrogram, load_audio, N_SAMPLES

from transformers import WhisperFeatureExtractor
import soundfile as sf

wav_path = "/scratch/pa2753/experiments/whisper_asr/smoke_test_clip.wav"

# SimulStreaming/openai-whisper path
sw_audio = load_audio(wav_path)
sw_mel = log_mel_spectrogram(sw_audio, n_mels=128, padding=N_SAMPLES)
print("SimulStreaming audio: shape", sw_audio.shape, "dtype", sw_audio.dtype, "min/max", sw_audio.min(), sw_audio.max())
print("SimulStreaming mel: shape", sw_mel.shape, "min/max", sw_mel.min().item(), sw_mel.max().item())

# HF path (matches what whisper_eval.py / whisper_finetune.py actually use)
fe = WhisperFeatureExtractor.from_pretrained("/scratch/pa2753/experiments/whisper_asr/whisper_largev3_specaug_3way_full_seed1/best")
wav_np, sr = sf.read(wav_path)
print("raw wav from soundfile: shape", wav_np.shape, "sr", sr, "dtype", wav_np.dtype, "min/max", wav_np.min(), wav_np.max())
hf_feat = fe(wav_np, sampling_rate=sr, return_tensors="pt")
hf_mel = hf_feat.input_features[0]
print("HF mel: shape", hf_mel.shape, "min/max", hf_mel.min().item(), hf_mel.max().item())

# Compare overlapping region (both padded/trimmed to 3000 frames, 128 mels)
n = min(sw_mel.shape[-1], hf_mel.shape[-1])
diff = (sw_mel[:, :n] - hf_mel[:, :n]).abs()
print("mel diff over first", n, "frames: max", diff.max().item(), "mean", diff.mean().item())
