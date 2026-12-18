"""Blind listening test for a synthetic run whose sentences have no real counterpart.

The paired builder (make_listening_test.py) needs the same sentence spoken by the patient
and by Higgs. The stitched-reference runs were generated from LibriSpeech text, so there
is no such pairing. This wrapper builds pseudo-pairs (a random real clip next to a random
synthetic clip) and reuses the paired builder's trial logic, page and encoding unchanged.

Two things it does to keep the test honest about that mismatch:
  * Only synthetic clips whose length is in the range of real patient clips are eligible.
    Otherwise duration alone identifies the synthetic condition. This makes the test
    KINDER to the synthetic speech: long and runaway renders are excluded by construction.
  * The probe transcript can be withheld (--hide-probe-text). LibriSpeech prose and the
    patient's short legal sentences read very differently, so showing the words would let
    a listener pick the synthetic clip by content. The real text is kept in the key.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import random
import sys

sys.path.insert(0, "/scratch/pa2753/tts_eval")
import make_listening_test as m  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--condition", required=True, help="label stored in the key, e.g. stitch5")
    ap.add_argument("--out", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--n-trials", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20260920)
    ap.add_argument("--min-dur", type=float, default=2.5)
    ap.add_argument("--max-dur", type=float, default=9.0)
    ap.add_argument("--max-words", type=int, default=12)
    ap.add_argument("--hide-probe-text", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    real = [r for r in csv.DictReader(open(f"{args.run_dir}/manifests/real_manifest.csv"))
            if r["speaker"] == "bingge" and float(r["duration_sec"]) >= 1.0]
    syn_all = [r for f in sorted(glob.glob(f"{args.run_dir}/synthetic/metadata/*.csv"))
               for r in csv.DictReader(open(f))]
    syn = [r for r in syn_all
           if args.min_dur <= float(r["duration_sec"]) <= args.max_dur
           and len(r["transcript"].split()) <= args.max_words]
    print(f"{args.condition}: {len(syn)}/{len(syn_all)} synthetic clips eligible "
          f"({args.min_dur}-{args.max_dur}s, <= {args.max_words} words); {len(real)} real clips")
    if len(syn) < args.n_trials // 2:
        raise SystemExit("not enough eligible synthetic clips")

    rng.shuffle(real)
    rng.shuffle(syn)
    n = min(len(real), len(syn))
    pairs = [{
        "norm": r["norm_transcript"], "transcript": r["transcript"],
        "real_path": r["audio_path"], "real_dur": float(r["duration_sec"]),
        "syn_path": s["audio_path"], "syn_dur": float(s["duration_sec"]),
        "syn_text": s["transcript"],
    } for r, s in zip(real[:n], syn[:n])]

    trials = m.build_trials(pairs, args.n_trials, args.seed)
    n_syn = sum(t["probe_kind"] == "synthetic" for t in trials)
    print(f"{len(trials)} trials ({n_syn} synthetic probes)")

    dur = {p["syn_path"]: p["syn_dur"] for p in pairs} | {p["real_path"]: p["real_dur"] for p in pairs}
    for t in trials:
        t["probe_text_actual"] = t["probe_text"]
        if args.hide_probe_text:
            t["probe_text"] = ""

    paths = sorted({p for t in trials for p in (t["anchor_path"], t["probe_path"])})
    clips = {}
    for i, p in enumerate(paths, 1):
        clips[p] = m.load_ogg_b64(p)
        if i % 10 == 0:
            print(f"  encoded {i}/{len(paths)}", flush=True)

    open(args.out, "w").write(m.render(trials, clips))
    json.dump({
        "seed": args.seed, "n_trials": len(trials), "condition": args.condition,
        "probe_text_hidden": bool(args.hide_probe_text),
        "key": [{"index": t["index"], "probe_kind": t["probe_kind"],
                 "condition": args.condition if t["probe_kind"] == "synthetic" else "real",
                 "probe_path": t["probe_path"], "anchor_path": t["anchor_path"],
                 "probe_text": t["probe_text_actual"], "probe_dur": dur.get(t["probe_path"])}
                for t in trials],
    }, open(args.key, "w"), indent=1)
    probe_syn = [dur[t["probe_path"]] for t in trials if t["probe_kind"] == "synthetic"]
    probe_real = [dur[t["probe_path"]] for t in trials if t["probe_kind"] == "real"]
    print(f"probe duration mean: synthetic {sum(probe_syn) / len(probe_syn):.1f}s, "
          f"real {sum(probe_real) / len(probe_real):.1f}s")
    print(f"wrote {args.out} and {args.key}")


if __name__ == "__main__":
    main()
