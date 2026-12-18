"""Side-by-side comparison of the generation variants, plus the two analyses that make the
comparison interpretable:

  * seed noise: the stitch5 reference was generated with three seeds. How far a single sentence's
    length moves between seeds says how much of the "per-sentence pace is uncontrolled" finding
    is just sampling randomness, and gives the scale a real difference between variants must beat.
  * sampling tests: each is compared with the default-setting stitch5 run on the SAME sentences
    (paired), so a difference is not a sentence-mix difference.

Reads out_v2/gen_<variant>/ (per_utterance.csv, neural shards) and pairs_gen_<variant>.json.
Everything is per sentence: one synthetic clip per sentence, paired with the real clip of that sentence.
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, "/scratch/pa2753/tts_eval")
from neural_metrics_v2 import _excluded_real_paths, _unit  # noqa: E402

OUT_V2 = "/scratch/pa2753/tts_eval/out_v2"
PAIRS = "/scratch/pa2753/tts_eval/pairs_gen_{v}.json"
GEN = "/scratch/pa2753/gen_runs"
VARIANTS = ["R1_stitch5_s1", "R1b_stitch10_s1", "R2_median1_s1", "R3_median5_s1",
            "R1_stitch5_s2", "R1_stitch5_s3", "S_ras_off", "S_temp07", "S_temp13", "S_scene"]
SEEDS = ["R1_stitch5_s1", "R1_stitch5_s2", "R1_stitch5_s3"]
SAMPLING = ["S_ras_off", "S_temp07", "S_temp13", "S_scene"]
BASELINE_RUN = "patient_base"


def norm(text: str) -> str:
    t = re.sub(r"\[[^\]]+\]", " ", text.replace("﻿", " "))
    return re.sub(r"\s+", " ", re.sub(r"[^A-Za-z0-9']+", " ", t)).strip().lower()


def fl(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def load(v: str, prefix: str = "gen_") -> dict:
    d = f"{OUT_V2}/{prefix}{v}"
    pros = list(csv.DictReader(open(f"{d}/per_utterance.csv")))
    syn = {norm(r["transcript"]): r for r in pros if r["group"] == "synthetic" and not r["error"]}
    real_by_path = {r["audio_path"]: r for r in pros if r["group"] == "real" and not r["error"]}
    ref = [r for r in pros if r["group"] == "reference" and not r["error"]]
    # neural
    rows, embs = [], {"wavlm": [], "titanet": []}
    for f in sorted(glob.glob(f"{d}/neural.shard*.csv")):
        rows += list(csv.DictReader(open(f)))
        z = np.load(f.replace(".csv", ".npz"))
        for m in embs:
            embs[m].append(z[m])
    embs = {m: np.concatenate(a) for m, a in embs.items()}
    excluded = _excluded_real_paths(f"{GEN}/{v}/manifests/references.csv")
    pool = [i for i, r in enumerate(rows) if r["group"] == "real" and not r["error"] and r["audio_path"] not in excluded]
    sim = {}
    for m in embs:
        E = _unit(embs[m])
        c = E[pool].mean(axis=0)
        sim[m] = {rows[i]["audio_path"]: float(E[i] @ c / (np.linalg.norm(c) + 1e-10))
                  for i, r in enumerate(rows) if r["group"] == "synthetic" and not r["error"]}
    neural = {norm(r["transcript"]): r for r in rows if r["group"] == "synthetic" and not r["error"]}
    pairs = json.load(open(PAIRS.format(v=v)))
    return {"syn": syn, "real": real_by_path, "ref": ref[0] if ref else None, "neural": neural,
            "sim": sim, "pairs": pairs}


def subset_metrics(data: dict, keys: set[str] | None) -> dict:
    pairs = [p for p in data["pairs"] if keys is None or p["norm"] in keys]
    syn = [data["syn"][p["norm"]] for p in pairs if p["norm"] in data["syn"]]
    out = {"n_sentences": len({p["norm"] for p in pairs})}
    ratios, lr = [], []
    for p in pairs:
        s, r = data["syn"].get(p["norm"]), data["real"].get(p["real_path"])
        if s and r and fl(r["duration_sec"]) > 0 and fl(s["duration_sec"]) > 0:
            ratio = fl(s["duration_sec"]) / fl(r["duration_sec"])
            ratios.append(ratio)
    ratios = np.array(ratios)
    if ratios.size:
        lr = np.log(ratios)
        out.update(dur_geo=float(np.exp(lr.mean())), dur_logsd=float(lr.std(ddof=1)),
                   dur_within20=float(np.mean((ratios >= 0.8) & (ratios <= 1.25))))
    for k, col in (("f0", "f0_mean_hz"), ("artic", "articulation_rate_wps"), ("rate", "speaking_rate_wps"),
                   ("pauses", "pause_count"), ("f0std", "f0_std_semitones"), ("flat", "spectral_flatness")):
        out[k] = float(np.nanmean([fl(r[col]) for r in syn])) if syn else float("nan")
    ns = [data["neural"][p["norm"]] for p in pairs if p["norm"] in data["neural"]]
    nn = {p["norm"] for p in pairs}
    ns = [data["neural"][k] for k in nn if k in data["neural"]]
    if ns:
        out["wer"] = float(np.mean([fl(r["wer"]) for r in ns]))
        tot = sum(int(r["n_ref"]) for r in ns)
        out["ins"] = sum(int(r["n_ins"]) for r in ns) / tot
        out["del"] = sum(int(r["n_del"]) for r in ns) / tot
        for m in ("titanet", "wavlm"):
            out[m] = float(np.mean([data["sim"][m][r["audio_path"]] for r in ns if r["audio_path"] in data["sim"][m]]))
    return out


def fmt(x, d=2):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def main() -> None:
    data = {v: load(v) for v in VARIANTS}
    md = ["# Generation variants (patient bingge, patient's own sentences)", ""]

    # real / reference context, from the baseline run's real clips paired the same way
    base = load("R1_stitch5_s1")
    real_rows = [base["real"][p["real_path"]] for p in base["pairs"] if p["real_path"] in base["real"]]
    ctx = {k: float(np.nanmean([fl(r[c]) for r in real_rows]))
           for k, c in (("f0", "f0_mean_hz"), ("artic", "articulation_rate_wps"), ("rate", "speaking_rate_wps"),
                        ("pauses", "pause_count"), ("f0std", "f0_std_semitones"), ("flat", "spectral_flatness"))}
    ceil = json.load(open(f"{OUT_V2}/gen_R1_stitch5_s1/neural_summary.json"))["overall"]["simo"]
    ceil_t = ceil["titanet"]["real_ceiling_leave_one_out"]["mean"]
    ceil_w = ceil["wavlm"]["real_ceiling_leave_one_out"]["mean"]
    md.append(f"Real clips (same 354 pairs): pitch {ctx['f0']:.1f} Hz, articulation {ctx['artic']:.2f} words/s, "
              f"speaking rate {ctx['rate']:.2f}, pauses {ctx['pauses']:.2f}. Voice-match ceilings (real vs real): "
              f"TitaNet {ceil_t:.3f}, WavLM {ceil_w:.3f}.")
    md.append("")

    # 1. all variants, full sentence set (sampling tests use their own 120)
    md += ["## All variants", "",
           "| Variant | n | reference pitch | pitch | reference pace | articulation | TitaNet | WavLM | word err | ins | del | length x geo | length log-sd | within ±20% |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for v in VARIANTS:
        m = subset_metrics(data[v], None)
        r = data[v]["ref"] or {}
        md.append(f"| {v} | {m['n_sentences']} | {fmt(fl(r.get('f0_mean_hz')), 0)} | {fmt(m['f0'], 0)} | "
                  f"{fmt(fl(r.get('articulation_rate_wps')))} | {fmt(m['artic'])} | {fmt(m.get('titanet'), 3)} | "
                  f"{fmt(m.get('wavlm'), 3)} | {fmt(m.get('wer'))} | {fmt(m.get('ins'))} | {fmt(m.get('del'))} | "
                  f"{fmt(m.get('dur_geo'))} | {fmt(m.get('dur_logsd'))} | {fmt(100 * m.get('dur_within20', float('nan')), 0)}% |")
    md.append("")

    # 2. seed noise
    md += ["## Seed noise (stitch5, three seeds, same 308 sentences)", ""]
    per = [subset_metrics(data[v], None) for v in SEEDS]
    md.append("| Metric | seed 1 | seed 2 | seed 3 | sd across seeds |")
    md.append("|---|---:|---:|---:|---:|")
    for k, label, d in (("f0", "pitch (Hz)", 1), ("artic", "articulation (words/s)", 3), ("titanet", "TitaNet", 3),
                        ("wer", "word error", 3), ("ins", "insertions/word", 3), ("dur_logsd", "length log-sd vs real", 3),
                        ("dur_within20", "within ±20% of real length", 3)):
        vals = [p.get(k, float("nan")) for p in per]
        md.append(f"| {label} | " + " | ".join(fmt(x, d) for x in vals) + f" | {fmt(float(np.nanstd(vals, ddof=1)), d)} |")
    # per-sentence: how much does one sentence's length move between seeds?
    common = set(data[SEEDS[0]]["syn"]) & set(data[SEEDS[1]]["syn"]) & set(data[SEEDS[2]]["syn"])
    L = np.array([[math.log(fl(data[v]["syn"][k]["duration_sec"])) for v in SEEDS] for k in sorted(common)])
    within = float(np.sqrt(np.mean(L.var(axis=1, ddof=1))))
    between = float(L.mean(axis=1).std(ddof=1))
    lr_real = subset_metrics(data[SEEDS[0]], None)["dur_logsd"]
    md += ["", f"Per sentence, the length of the *same* sentence and reference varies between seeds by a log-sd of "
               f"**{within:.2f}** (about ±{100 * (math.exp(within) - 1):.0f}%), while sentences differ from each other by "
               f"{between:.2f}. The synthetic-vs-real length spread is {lr_real:.2f}. So about "
               f"{100 * within ** 2 / lr_real ** 2:.0f}% of the variance in that spread is pure sampling noise (seed), "
               f"the rest is sentence and real-clip differences.", ""]

    # 3. sampling tests, paired against default stitch5 seed 1 on the same 120 sentences
    keys = set(data["S_ras_off"]["syn"])
    md += ["## Sampling tests (stitch5, same 120 sentences, seed 1)", "",
           "| Variant | pitch | articulation | TitaNet | word err | ins | del | length log-sd | within ±20% | pauses | flatness |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for v in ["R1_stitch5_s1"] + SAMPLING:
        m = subset_metrics(data[v], keys)
        label = "default (R1_stitch5_s1)" if v == "R1_stitch5_s1" else v
        md.append(f"| {label} | {fmt(m['f0'], 0)} | {fmt(m['artic'])} | {fmt(m.get('titanet'), 3)} | {fmt(m.get('wer'))} | "
                  f"{fmt(m.get('ins'))} | {fmt(m.get('del'))} | {fmt(m.get('dur_logsd'))} | "
                  f"{fmt(100 * m.get('dur_within20', float('nan')), 0)}% | {fmt(m['pauses'])} | {fmt(m['flat'], 4)} |")
    md.append("")
    md.append(f"For scale: the seed-to-seed sd of TitaNet is {fmt(float(np.nanstd([p.get('titanet', float('nan')) for p in per], ddof=1)), 3)} "
              f"and of word error {fmt(float(np.nanstd([p.get('wer', float('nan')) for p in per], ddof=1)), 3)} "
              "(on 308 sentences; the 120-sentence sampling tests are noisier). A sampling change smaller than that is not a finding.")

    text = "\n".join(md) + "\n"
    open(f"{OUT_V2}/generation_variants_summary.md", "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
