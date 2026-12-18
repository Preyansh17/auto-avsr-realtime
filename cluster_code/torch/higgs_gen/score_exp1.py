"""Score exp1: for each of the 6 conditions' hand-built, reference-vocabulary-only sentences,
transcribe with the same HuBERT model used everywhere else and report word error rate (did it
say the requested words) plus deletion/insertion counts (same read as the rest of this eval:
deletion suggests words got mumbled/dropped, insertion suggests it added things that weren't
asked for).

Small N by design (this is a probe, not a statistical run) -- printed per-sentence, not just
aggregated, since with 4-8 clips per condition the individual cases ARE the result.
"""
import csv
import glob
import re
import unicodedata

import jiwer
import numpy as np
import torch
from transformers import HubertForCTC, Wav2Vec2Processor

SR = 16000
ASR_MODEL = "facebook/hubert-large-ls960-ft"
CONDITIONS = ["bingge_1clip", "bingge_stitch5", "bingge_stitch10", "bingge_lowpitch5",
              "m04_median1", "m04_median5"]


def normalize(text):
    text = unicodedata.normalize("NFKC", text).upper()
    text = re.sub(r"[^A-Z' ]+", " ", text)
    return " ".join(text.split())


def load(path):
    import librosa
    wav, _ = librosa.load(path, sr=SR, mono=True)
    return wav.astype("float32")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = Wav2Vec2Processor.from_pretrained(ASR_MODEL)
    model = HubertForCTC.from_pretrained(ASR_MODEL).to(device).eval()

    rows_out = []
    for cond in CONDITIONS:
        meta = glob.glob(f"/scratch/pa2753/gen_runs/EXP1_{cond}/synthetic/metadata/*.csv")[0]
        rows = list(csv.DictReader(open(meta)))
        print(f"\n===== {cond}  (n={len(rows)}, vocab used to build these sentences: reference-only)")
        wers = []
        for r in rows:
            wav = load(r["audio_path"])
            with torch.inference_mode():
                inputs = proc(wav, sampling_rate=SR, return_tensors="pt").to(device)
                ids = torch.argmax(model(**inputs).logits, dim=-1)
            hyp = normalize(proc.batch_decode(ids)[0])
            ref = normalize(r["transcript"])
            out = jiwer.process_words(ref, hyp if hyp else "<empty>")
            wer = jiwer.wer(ref, hyp) if hyp else 1.0
            wers.append(wer)
            print(f"  ref: {r['transcript']!r}")
            print(f"  hyp: {hyp!r}   wer={wer:.2f}  sub={out.substitutions} del={out.deletions} ins={out.insertions}  dur={float(r['duration_sec']):.1f}s")
            rows_out.append({"condition": cond, "ref": r["transcript"], "hyp": hyp, "wer": wer,
                             "sub": out.substitutions, "del": out.deletions, "ins": out.insertions,
                             "dur": r["duration_sec"], "audio_path": r["audio_path"]})
        print(f"  -- mean WER {np.mean(wers):.2f}  (n={len(wers)})")

    with open("/scratch/pa2753/higgs_gen/exp1_scored.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    print("\nwrote /scratch/pa2753/higgs_gen/exp1_scored.csv")


if __name__ == "__main__":
    main()
