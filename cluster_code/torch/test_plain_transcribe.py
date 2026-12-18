import sys
sys.path.insert(0, "/scratch/pa2753/third_party/SimulStreaming")
from simulstreaming.whisper.simul_whisper.whisper import load_model
from simulstreaming.whisper.simul_whisper.whisper.audio import log_mel_spectrogram, N_SAMPLES, load_audio, pad_or_trim

model = load_model(
    name="/scratch/pa2753/experiments/whisper_asr/whisper_largev3_specaug_3way_full_seed1/openai_format/large-v3-patient-ft.pt",
    download_root="/scratch/pa2753/experiments/whisper_asr/whisper_largev3_specaug_3way_full_seed1/openai_format",
)
print("model.dims.n_mels =", model.dims.n_mels)
audio = load_audio("/scratch/pa2753/experiments/whisper_asr/smoke_test_clip.wav")
mel = log_mel_spectrogram(audio, n_mels=model.dims.n_mels, padding=N_SAMPLES).to(model.device)
mel = pad_or_trim(mel, N_SAMPLES // 160)  # 3000 frames
from simulstreaming.whisper.simul_whisper.whisper.decoding import DecodingOptions, decode
options = DecodingOptions(language="en", task="transcribe", without_timestamps=True)
result = decode(model, mel, options)
print("PLAIN TRANSCRIBE RESULT:", repr(result.text))
