"""Separate genuine dysarthria-like unintelligibility from generation failure.

A synthetic clip can score a high WER for two very different reasons: it imitated the
patient's imprecise articulation, or Higgs kept talking and produced audio unrelated to
the prompt. The second is a bug, not a feature, and the two are told apart by whether
the render length is plausible for the text.
"""
from __future__ import annotations

import argparse
import csv
import json

import numpy as np

WPS_FLOOR = 0.30   # below this a render is implausibly long for its text
WPS_CEIL = 4.0     # above this it is implausibly rushed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--neural-csv", required=True)
    ap.add_argument("--pairs", help="optional, adds real/synth duration ratios")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.neural_csv)))
    dur = {}
    if args.pairs:
        for p in json.load(open(args.pairs)):
            dur[p["real_path"]] = p["real_dur"]
            dur[p["syn_path"]] = p["syn_dur"]

    for group in ("real", "synthetic"):
        g = [r for r in rows if r["group"] == group and r.get("wer")]
        if not g:
            continue
        wer = np.array([float(r["wer"]) for r in g])
        n_words = np.array([max(1, len(r["transcript"].split())) for r in g])
        n_hyp = np.array([len((r.get("hypothesis") or "").split()) for r in g])

        print(f"\n===== {group}  (n={len(g)})")
        print(f"  WER mean {wer.mean():.3f}  median {np.median(wer):.3f}")
        print(f"  WER > 1.0 (insertion-dominated): {100 * np.mean(wer > 1.0):.1f}%")
        print(f"  WER == 0 (perfect):              {100 * np.mean(wer == 0):.1f}%")
        print(f"  hypothesis/reference word ratio: mean {(n_hyp / n_words).mean():.2f}  "
              f"median {np.median(n_hyp / n_words):.2f}")
        print(f"  empty hypothesis:                {100 * np.mean(n_hyp == 0):.1f}%")

        if dur:
            d = np.array([dur.get(r["audio_path"], np.nan) for r in g], dtype=float)
            ok = np.isfinite(d) & (d > 0)
            if ok.any():
                wps = n_words[ok] / d[ok]
                implausible = (wps < WPS_FLOOR) | (wps > WPS_CEIL)
                print(f"  words/sec: median {np.median(wps):.2f}  "
                      f"p05 {np.percentile(wps, 5):.2f}  p95 {np.percentile(wps, 95):.2f}")
                print(f"  implausible length (<{WPS_FLOOR} or >{WPS_CEIL} w/s): "
                      f"{100 * implausible.mean():.1f}%")
                w = wer[ok]
                if implausible.any() and (~implausible).any():
                    print(f"    WER on implausible-length clips: {w[implausible].mean():.3f}")
                    print(f"    WER on plausible-length clips:   {w[~implausible].mean():.3f}")
                if len(w) > 2 and np.std(wps) > 0:
                    print(f"  corr(words_per_sec, WER) = {np.corrcoef(wps, w)[0, 1]:+.3f}")


if __name__ == "__main__":
    main()
