"""Score real vs synthetic patient clips with PathBench evaluators.

Input is the paired-sentence file (real clip + Higgs clip per sentence), so every
comparison is same-text. Scores are per utterance; the summary reports group means,
Cohen's d, and a paired Wilcoxon test.

Evaluators (all run without the 35 GB n-gram archive):
  artp          reference-based; forced-aligns the known transcript, needs espeak phonemes
  artp_old      reference-free phonetic confidence (PhoneticConfidenceEvaluator)
  dartp         reference-free; English ASR + 5-gram LM double-decode, PathBench's best
                reference-free method. Needs kenlm and lms/wiki_en_token.arpa.bin (14.6GB;
                run from a directory with a "lms" subdir, or symlink one - the evaluator
                hardcodes the relative path "lms" and does not take it as an argument).
  cpp           cepstral peak prominence (voice quality)
  praat_rate    Praat syllable-nuclei speech rate
  std_pitch     pitch variability
  wada_snr      noise estimate; included to quantify the real-vs-synthetic recording channel
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import math
import sys
import time

import numpy as np

LANG = "en-us"  # espeak's English voice is "en-us"; bare "en" is rejected by this backend


def build_evaluators(include_dartp: bool = False):
    from pathbench import (
        ArticulatoryPrecisionEvaluator,
        CPPEvaluator,
        DirectPEREvaluator,
        PEREvaluator,
        PhoneticConfidenceEvaluator,
        PraatSpeechRateEvaluator,
        StdPitchEvaluator,
        WadaSnrEvaluator,
    )

    # (name, evaluator, needs_transcript)
    evs = [
        ("artp", ArticulatoryPrecisionEvaluator(), True),
        ("artp_old", PhoneticConfidenceEvaluator(), False),
        ("cpp", CPPEvaluator(), False),
        ("praat_rate", PraatSpeechRateEvaluator(), False),
        ("std_pitch", StdPitchEvaluator(), False),
        ("wada_snr", WadaSnrEvaluator(), False),
        # PER/DirectPER: phoneme error rate. Neither needs the LM, so unlike DArtP they
        # cannot be fooled by an LM hallucinating a plausible sentence over garbled audio
        # (see the DArtP hallucination finding, 2026-09-25) - they only compare phonemes,
        # no language-model prior involved.
        ("per", PEREvaluator(language=LANG), True),
        ("dper", DirectPEREvaluator(), True),
    ]
    if include_dartp:
        # Separate flag: this one loads a 14.6GB LM and a second wav2vec2 model, so it is
        # skippable for a quick rerun of the cheap evaluators.
        from pathbench import ArtPDoubleASREvaluator
        evs.append(("dartp", ArtPDoubleASREvaluator(language=LANG), False))
    return evs


def score_one(ev, needs_text, uid, path, text):
    # PathBench prints per-utterance debugging (phoneme lists, tensors); keep logs readable.
    sink = io.StringIO()
    try:
        with contextlib.redirect_stdout(sink):
            if needs_text:
                val = ev.score(uid, path, text, LANG)
            else:
                val = ev.score(uid, path)
    except Exception as exc:  # one bad clip must not kill the sweep
        return float("nan"), f"{type(exc).__name__}: {str(exc)[:80]}"
    if val is None:
        return float("nan"), "returned None"
    return float(val), ""


def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    sp = math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((b.mean() - a.mean()) / sp) if sp > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=None, help="score only the first N pairs (smoke test)")
    ap.add_argument("--dartp", action="store_true", help="also run DArtP (needs lms/wiki_en_token.arpa.bin)")
    args = ap.parse_args()

    import os
    os.makedirs(args.out_dir, exist_ok=True)
    pairs = json.load(open(args.pairs))
    if args.limit:
        pairs = pairs[: args.limit]

    evs = build_evaluators(include_dartp=args.dartp)
    names = [n for n, _, _ in evs]
    rows, t0 = [], time.time()
    for i, p in enumerate(pairs):
        for group, path in (("real", p["real_path"]), ("synthetic", p["syn_path"])):
            row = {"pair": i, "group": group, "audio_path": path, "transcript": p["transcript"]}
            for name, ev, needs_text in evs:
                val, err = score_one(ev, needs_text, f"{group}{i}", path, p["transcript"])
                row[name] = val
                if err:
                    row[f"{name}_err"] = err
            rows.append(row)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(pairs)} pairs  ({time.time() - t0:.0f}s)", flush=True)

    fields = ["pair", "group", "audio_path", "transcript"] + names + [f"{n}_err" for n in names]
    with open(f"{args.out_dir}/pathbench_per_utterance.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    from scipy.stats import wilcoxon

    real = {r["pair"]: r for r in rows if r["group"] == "real"}
    syn = {r["pair"]: r for r in rows if r["group"] == "synthetic"}
    lines = ["| Evaluator | n valid (real/syn) | Real mean±sd | Synthetic mean±sd | Cohen's d | paired Wilcoxon p |",
             "|---|---:|---:|---:|---:|---:|"]
    summary = {}
    for n in names:
        rv = np.array([real[k][n] for k in real], float)
        sv = np.array([syn[k][n] for k in real], float)
        ok = np.isfinite(rv) & np.isfinite(sv)
        pval = float("nan")
        if ok.sum() >= 10 and np.any(rv[ok] != sv[ok]):
            pval = float(wilcoxon(rv[ok], sv[ok]).pvalue)
        d = cohens_d(rv, sv)
        summary[n] = {
            "n_real": int(np.isfinite(rv).sum()), "n_syn": int(np.isfinite(sv).sum()), "n_paired": int(ok.sum()),
            "real_mean": float(np.nanmean(rv)), "real_sd": float(np.nanstd(rv, ddof=1)),
            "syn_mean": float(np.nanmean(sv)), "syn_sd": float(np.nanstd(sv, ddof=1)),
            "cohens_d": d, "wilcoxon_p": pval,
        }
        s = summary[n]
        lines.append(f"| {n} | {s['n_real']}/{s['n_syn']} | {s['real_mean']:.4g}±{s['real_sd']:.3g} | "
                     f"{s['syn_mean']:.4g}±{s['syn_sd']:.3g} | {d:+.2f} | {pval:.2e} |")
    json.dump(summary, open(f"{args.out_dir}/pathbench_summary.json", "w"), indent=1)
    md = "\n".join(lines)
    open(f"{args.out_dir}/pathbench_summary.md", "w").write(md + "\n")
    print(md)
    print(f"\ndone in {time.time() - t0:.0f}s; failures per evaluator:",
          {n: int(sum(1 for r in rows if r.get(f'{n}_err')) ) for n in names})


if __name__ == "__main__":
    sys.exit(main())
