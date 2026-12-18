"""Exp 2: 'unseen sentence, word overlap fine' is only meaningful if the sentence tested isn't
literally the reference's own source sentence(s) (trivial memorization case). Check that across
the 6 conditions' existing 308/69-sentence generation runs -- if clean, no new generation is
needed for exp 2, we just filter and re-read metrics already computed.

Also reports word-overlap fraction per sentence against the reference vocabulary, since "some
words overlap, that's fine" was explicit -- this quantifies how much overlap already exists in
the runs we have, so exp2's claim is not just "technically unseen" but characterized.
"""
import csv
import json
import re


def words(t):
    return set(re.findall(r"[A-Za-z']+", t.lower()))


REFS = json.load(open("/scratch/pa2753/gen_runs/_refs/refs.json"))

# condition -> (pairs json OR real_manifest, ref key, is_paired)
CONDITIONS = [
    ("bingge_1clip", "/scratch/pa2753/tts_eval/pairs_patient_base.json", "original_1clip"),
    ("bingge_stitch5", "/scratch/pa2753/tts_eval/pairs_gen_R1_stitch5_s1.json", "stitch5"),
    ("bingge_stitch10", "/scratch/pa2753/tts_eval/pairs_gen_R1b_stitch10_s1.json", "stitch10"),
    ("bingge_lowpitch5", "/scratch/pa2753/tts_eval/pairs_gen_LP_low5_s1.json", "lowpitch5"),
]
M04_CONDITIONS = [
    ("m04_median1", "/scratch/pa2753/tts_eval/pairs_gen_M_median1_s1.json", "M04_median1"),
    ("m04_median5", "/scratch/pa2753/tts_eval/pairs_gen_M_median5_s1.json", "M04_median5"),
]

for name, pairs_path, ref_key in CONDITIONS + M04_CONDITIONS:
    ref_vocab = words(REFS[ref_key]["transcript"])
    ref_sentence_norm = re.sub(r"\s+", " ", REFS[ref_key]["transcript"].lower()).strip()
    pairs = json.load(open(pairs_path))
    n = len(pairs)
    identical = [p for p in pairs if re.sub(r"\s+", " ", p["transcript"].lower()).strip() == ref_sentence_norm]
    overlaps = []
    zero_overlap = 0
    for p in pairs:
        w = words(p["transcript"])
        frac = len(w & ref_vocab) / max(1, len(w))
        overlaps.append(frac)
        if frac == 0:
            zero_overlap += 1
    mean_overlap = sum(overlaps) / len(overlaps) if overlaps else float("nan")
    print(f"{name:20s} n={n:3d}  identical-to-reference={len(identical)}  "
          f"zero-word-overlap={zero_overlap} ({100*zero_overlap/n:.0f}%)  "
          f"mean word-overlap-fraction={mean_overlap:.2f}  ref_vocab_size={len(ref_vocab)}")
    if identical:
        for p in identical:
            print("   IDENTICAL:", p["transcript"])
