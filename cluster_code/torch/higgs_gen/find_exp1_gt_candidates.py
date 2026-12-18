"""Rebuild exp1 candidate sentences: instead of hand-built reference-vocab-only sentences (no
ground truth), find REAL sentences (already recorded, real audio exists) whose full wordset is
covered by each condition's reference-clip vocabulary. Generating these lets us score the
synthetic output directly against a real recording of the exact same sentence -- solving the
"no ground truth" problem raised for exp1.

Sources:
  - condition ref vocab: transcripts in /scratch/pa2753/gen_runs/_refs/refs.json
  - bingge real sentence pool (354 unique): /scratch/pa2753/tts_eval/pairs_patient_base.json
  - M04 real sentence pool (64 unique): /scratch/pa2753/pb_eval/torgo_items.csv (speaker==M04, source==real)
"""
import csv
import json
import re

REFS = json.load(open("/scratch/pa2753/gen_runs/_refs/refs.json"))

CONDITIONS = {
    "bingge_1clip": "original_1clip",
    "bingge_stitch5": "stitch5",
    "bingge_stitch10": "stitch10",
    "bingge_lowpitch5": "lowpitch5",
    "m04_median1": "M04_median1",
    "m04_median5": "M04_median5",
}


def words(text):
    return set(re.sub(r"[^a-z' ]+", " ", text.lower()).split())


# real sentence pools with their real audio path, for direct ground-truth comparison
bingge_pairs = json.load(open("/scratch/pa2753/tts_eval/pairs_patient_base.json"))
bingge_pool = {}
for r in bingge_pairs:
    bingge_pool[r["transcript"]] = r["real_path"]

torgo_rows = list(csv.DictReader(open("/scratch/pa2753/pb_eval/torgo_items.csv")))
m04_pool = {}
for r in torgo_rows:
    if r.get("speaker") == "M04" and r.get("source") == "real":
        m04_pool[r["transcript"]] = r["audio_path"]

print(f"bingge real pool: {len(bingge_pool)} sentences, M04 real pool: {len(m04_pool)} sentences\n")

for cond, ref_key in CONDITIONS.items():
    speaker = "M04" if cond.startswith("m04") else "bingge"
    pool = m04_pool if speaker == "M04" else bingge_pool
    ref_transcript = REFS[ref_key]["transcript"]
    ref_vocab = words(ref_transcript)
    ref_sentences = set(re.split(r"(?<=[a-zA-Z])\.\s+|(?<=[a-zA-Z])\s{2,}", ref_transcript)) if False else None

    matches = []
    for sent, real_path in pool.items():
        sw = words(sent)
        if sw and sw.issubset(ref_vocab):
            is_trivial = sent.strip().lower() in ref_transcript.lower()
            matches.append((sent, real_path, is_trivial))

    novel = [m for m in matches if not m[2]]
    trivial = [m for m in matches if m[2]]
    print(f"=== {cond}  (ref vocab size={len(ref_vocab)} words, from: {ref_key!r})")
    print(f"    ref transcript: {ref_transcript}")
    print(f"    {len(novel)} novel real-sentence matches (recombination), {len(trivial)} trivial (already in ref)")
    for sent, real_path, _ in novel:
        print(f"      + {sent!r}")
    print()
