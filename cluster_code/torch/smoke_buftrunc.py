"""Smoke test for train-time buffer truncation: verify alignment coverage on the
split_v1 merged train split and show what real truncations look like."""
import sys
sys.path.insert(0, "/home/pa2753/auto-avsr-realtime")

from asr_baselines.patient_audio import load_audio_examples, load_waveform

ROOT = "/scratch/th3482/LipVideoData/patient_legal298_legacy96_split_v1"
TRAIN = "/scratch/pa2753/avsr_realtime/labels/splitv1/merged/train_spm1023.csv"
SPM = "/home/pa2753/auto-avsr-realtime/spm/spm_unigram_1023.model"
ALIGNED = "/scratch/pa2753/carelesswhisper/csv_splitv1_merged/train.csv"

ex = load_audio_examples(ROOT, TRAIN, SPM, aligned_csv=ALIGNED)
n_aligned = sum(1 for e in ex if e.words)
print(f"\nCOVERAGE: {n_aligned}/{len(ex)} train examples have usable alignments\n")

# Exercise the real truncation path from the dataset class.
from asr_baselines.whisper_finetune import WhisperPatientDataset


class FakeProc:
    """Stand in for WhisperProcessor so we can inspect wav/text without loading the model."""
    class feature_extractor:
        @staticmethod
        def __call__(*a, **k):
            raise AssertionError("unused")

    class tokenizer:
        @staticmethod
        def __call__(*a, **k):
            raise AssertionError("unused")


ds = WhisperPatientDataset(ex, FakeProc(), 448, truncation_prob=1.0,
                           min_prefix_sec=1.0, prefix_margin_sec=0.5, truncation_seed=1)

print("Sample truncations (prob forced to 1.0):")
shown = 0
n_cut = 0
for e in ex:
    if not e.words:
        continue
    wav = load_waveform(e.path).numpy()
    new_wav, new_text = ds._truncate(wav, e)
    was_cut = len(new_wav) < len(wav)
    if was_cut:
        n_cut += 1
    if shown < 8 and was_cut:
        print(f"\n  audio {len(wav)/16000:.2f}s -> {len(new_wav)/16000:.2f}s")
        print(f"  full : {e.text!r}")
        print(f"  prefix: {new_text!r}")
        print(f"  word ends: {[round(t,2) for _, t in e.words]}")
        shown += 1

print(f"\n{n_cut}/{n_aligned} aligned examples actually got cut on this RNG draw "
      f"(rest kept whole: cut landed before word 1 or after the last word)")
