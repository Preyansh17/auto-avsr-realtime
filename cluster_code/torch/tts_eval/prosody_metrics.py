"""CPU-only prosodic / rhythmic comparison of real patient speech vs Higgs synthetic speech.

Answers the question "does the synthetic speech match the patient's tone, pace and rhythm"
with distribution-level statistics rather than downstream WER.

Usage
-----
    python prosody_metrics.py \
        --pairs pairs_patient_base.json \
        --out-dir out/patient_base

    python prosody_metrics.py \
        --real-manifest  RUN/manifests/real_manifest.csv \
        --synth-metadata 'RUN/synthetic/metadata/*.csv' \
        --out-dir out/paperstyle

The paired form additionally reports per-pair ratios (synthetic / real for the same
sentence), which is the only way to see pace control as opposed to pace on average.
"""
from __future__ import annotations

import os

# Keep each worker single-threaded; parallelism comes from the pool, and oversubscribing
# BLAS on top of it only causes contention.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import glob
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

SR = 16000
FRAME = 400          # 25 ms
HOP = 160            # 10 ms
PAUSE_MIN_SEC = 0.15
F0_MIN = 50.0
F0_MAX = 400.0

FEATURES = [
    "duration_sec",
    "speaking_rate_wps",
    "articulation_rate_wps",
    "voiced_fraction",
    "pause_count",
    "pause_total_sec",
    "pause_ratio",
    "mean_pause_sec",
    "f0_mean_hz",
    "f0_std_semitones",
    "f0_range_semitones",
    "f0_slope_abs_st_per_sec",
    "rms_mean_db",
    "rms_std_db",
    "dynamic_range_db",
    "spectral_centroid_hz",
    "spectral_tilt_db_per_khz",
    "spectral_flatness",
    "zcr",
    "syllable_rate_hz",
    "modulation_depth",
    "envelope_npvi",
]


# --------------------------------------------------------------------------- #
# feature extraction
# --------------------------------------------------------------------------- #
def _load(path: str) -> np.ndarray:
    import librosa

    wav, _ = librosa.load(path, sr=SR, mono=True)
    return wav.astype(np.float32)


def _db(x: np.ndarray, floor: float = 1e-10) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(x, floor))


def _hz_to_semitones(f0: np.ndarray, ref: float) -> np.ndarray:
    return 12.0 * np.log2(np.maximum(f0, 1e-6) / max(ref, 1e-6))


def _speech_mask(rms_db: np.ndarray) -> np.ndarray:
    """Energy VAD relative to the utterance's own peak. Robust to level differences
    between a 24 kHz TTS render and a phone-recorded patient clip."""
    if rms_db.size == 0:
        return np.zeros(0, dtype=bool)
    peak = np.percentile(rms_db, 95)
    return rms_db > (peak - 30.0)


def _pause_stats(mask: np.ndarray, hop_sec: float) -> tuple[int, float, float]:
    """Silences strictly inside the utterance; leading/trailing silence is excluded so
    that a TTS model padding its output does not read as a pause."""
    if not mask.any():
        return 0, 0.0, 0.0
    first, last = int(np.argmax(mask)), len(mask) - 1 - int(np.argmax(mask[::-1]))
    interior = mask[first : last + 1]
    runs, count, total = 0, 0, 0.0
    for is_speech in interior:
        if not is_speech:
            runs += 1
        else:
            if runs * hop_sec >= PAUSE_MIN_SEC:
                count += 1
                total += runs * hop_sec
            runs = 0
    if runs * hop_sec >= PAUSE_MIN_SEC:
        count += 1
        total += runs * hop_sec
    return count, total, float(len(interior) * hop_sec)


def _envelope_rhythm(wav: np.ndarray) -> tuple[float, float, float]:
    """Syllable-rate proxies straight from the amplitude envelope: no forced alignment
    needed, so this works on synthetic audio whose phone content may not match the text.

    Returns (syllable_rate_hz, modulation_depth, envelope_npvi).
    """
    import scipy.signal as sps

    if wav.size < SR // 4:
        return float("nan"), float("nan"), float("nan")

    # Broadband envelope, downsampled to 200 Hz, low-passed at 16 Hz.
    env = np.abs(sps.hilbert(wav))
    ds = 80  # 16000 / 80 = 200 Hz
    env = sps.decimate(env, ds, ftype="fir", zero_phase=True)
    env_sr = SR / ds
    b, a = sps.butter(4, 16.0 / (env_sr / 2), btype="low")
    env = sps.filtfilt(b, a, env)
    env = np.maximum(env, 0.0)
    if env.max() <= 0:
        return float("nan"), float("nan"), float("nan")

    # Modulation depth: how much the envelope actually swings (flat = robotic).
    depth = float(env.std() / (env.mean() + 1e-10))

    # Syllable-like events, from envelope peaks. An earlier version took the argmax of
    # the envelope modulation spectrum over 2-10 Hz, but that PSD decays monotonically,
    # so the peak pinned to the low band edge and every utterance scored exactly 2.0 Hz.
    # Counting peaks measures the same thing without the degeneracy.
    peaks, _ = sps.find_peaks(env, height=env.max() * 0.15, distance=int(env_sr * 0.08))
    syllable_rate = float(len(peaks) / (len(env) / env_sr)) if len(env) else float("nan")

    # nPVI over inter-peak intervals: durational variability between successive
    # syllable-like events. Dysarthric speech typically has elevated, irregular nPVI.
    if len(peaks) < 3:
        return syllable_rate, depth, float("nan")
    intervals = np.diff(peaks) / env_sr
    pairs = [
        abs(a_ - b_) / ((a_ + b_) / 2.0)
        for a_, b_ in zip(intervals[:-1], intervals[1:])
        if (a_ + b_) > 0
    ]
    npvi = float(100.0 * np.mean(pairs)) if pairs else float("nan")
    return syllable_rate, depth, npvi


def extract(path: str, transcript: str) -> dict[str, float]:
    import librosa

    out = {k: float("nan") for k in FEATURES}
    try:
        wav = _load(path)
    except Exception as exc:  # unreadable / truncated render
        out["error"] = f"load:{type(exc).__name__}"
        return out
    if wav.size == 0:
        out["error"] = "empty"
        return out

    hop_sec = HOP / SR
    duration = wav.size / SR
    n_words = max(1, len(transcript.split()))

    rms = librosa.feature.rms(y=wav, frame_length=FRAME, hop_length=HOP)[0]
    rms_db = _db(rms)
    mask = _speech_mask(rms_db)
    voiced_sec = float(mask.sum()) * hop_sec
    pause_count, pause_total, interior_sec = _pause_stats(mask, hop_sec)

    out["duration_sec"] = duration
    out["speaking_rate_wps"] = n_words / duration if duration > 0 else float("nan")
    out["articulation_rate_wps"] = n_words / voiced_sec if voiced_sec > 0 else float("nan")
    out["voiced_fraction"] = voiced_sec / duration if duration > 0 else float("nan")
    out["pause_count"] = float(pause_count)
    out["pause_total_sec"] = pause_total
    out["pause_ratio"] = pause_total / interior_sec if interior_sec > 0 else 0.0
    out["mean_pause_sec"] = pause_total / pause_count if pause_count else 0.0

    try:
        f0, voiced_flag, _ = librosa.pyin(
            wav, fmin=F0_MIN, fmax=F0_MAX, sr=SR, frame_length=1024, hop_length=HOP,
        )
        f0v = f0[np.isfinite(f0)]
        if f0v.size >= 3:
            ref = float(np.median(f0v))
            st = _hz_to_semitones(f0v, ref)
            out["f0_mean_hz"] = float(np.mean(f0v))
            out["f0_std_semitones"] = float(np.std(st))
            out["f0_range_semitones"] = float(np.percentile(st, 95) - np.percentile(st, 5))
            # Mean absolute frame-to-frame pitch movement: flat monotone -> near 0.
            # Mean, not median: pyin quantises f0 onto a fixed grid, so the median
            # frame-to-frame step collapses onto one grid value for every utterance.
            out["f0_slope_abs_st_per_sec"] = float(np.mean(np.abs(np.diff(st))) / hop_sec)
    except Exception:
        pass

    speech_db = rms_db[mask] if mask.any() else rms_db
    out["rms_mean_db"] = float(np.mean(speech_db))
    out["rms_std_db"] = float(np.std(speech_db))
    out["dynamic_range_db"] = float(np.percentile(rms_db, 95) - np.percentile(rms_db, 5))
    out["spectral_centroid_hz"] = float(
        np.mean(librosa.feature.spectral_centroid(y=wav, sr=SR, hop_length=HOP))
    )
    out["spectral_flatness"] = float(
        np.mean(librosa.feature.spectral_flatness(y=wav, hop_length=HOP))
    )
    out["zcr"] = float(np.mean(librosa.feature.zero_crossing_rate(wav, hop_length=HOP)))

    spec = np.abs(librosa.stft(wav, hop_length=HOP)).mean(axis=1)
    freqs = librosa.fft_frequencies(sr=SR)
    band = (freqs >= 100) & (freqs <= 6000)
    if band.sum() > 2:
        slope = np.polyfit(freqs[band] / 1000.0, _db(spec[band]), 1)[0]
        out["spectral_tilt_db_per_khz"] = float(slope)

    out["syllable_rate_hz"], out["modulation_depth"], out["envelope_npvi"] = _envelope_rhythm(wav)
    return out


def _extract_job(item: tuple[str, str, str, str]) -> dict:
    group, uid, path, transcript = item
    try:
        row = extract(path, transcript)
    except Exception as exc:
        # One bad render must not take down the whole sweep.
        row = {k: float("nan") for k in FEATURES}
        row["error"] = f"{type(exc).__name__}: {exc}"
    row.update({"group": group, "utt_id": uid, "audio_path": path, "transcript": transcript})
    return row


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
@dataclass
class Comparison:
    feature: str
    real_mean: float
    real_std: float
    syn_mean: float
    syn_std: float
    cohens_d: float
    ks_stat: float
    ks_p: float
    n_real: int
    n_syn: int


def _finite(values: list[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


def compare(real_rows: list[dict], syn_rows: list[dict]) -> list[Comparison]:
    from scipy import stats

    out = []
    for feat in FEATURES:
        r = _finite([row.get(feat, float("nan")) for row in real_rows])
        s = _finite([row.get(feat, float("nan")) for row in syn_rows])
        if r.size < 2 or s.size < 2:
            continue
        pooled = math.sqrt((r.var(ddof=1) + s.var(ddof=1)) / 2.0)
        d = (s.mean() - r.mean()) / pooled if pooled > 0 else float("nan")
        ks = stats.ks_2samp(r, s)
        out.append(
            Comparison(
                feature=feat,
                real_mean=float(r.mean()),
                real_std=float(r.std(ddof=1)),
                syn_mean=float(s.mean()),
                syn_std=float(s.std(ddof=1)),
                cohens_d=float(d),
                ks_stat=float(ks.statistic),
                ks_p=float(ks.pvalue),
                n_real=int(r.size),
                n_syn=int(s.size),
            )
        )
    return out


def paired_ratios(pairs: list[dict], by_path: dict[str, dict]) -> dict[str, dict[str, float]]:
    """Per-sentence synthetic/real ratios. The spread here is the pace-control signal:
    a mean ratio near 1.0 with a wide spread means the model is not tracking the
    patient's pace, it is only landing on it on average."""
    out = {}
    for feat in ("duration_sec", "speaking_rate_wps", "articulation_rate_wps", "syllable_rate_hz"):
        ratios = []
        for p in pairs:
            a = by_path.get(p["real_path"], {}).get(feat, float("nan"))
            b = by_path.get(p["syn_path"], {}).get(feat, float("nan"))
            if np.isfinite(a) and np.isfinite(b) and a > 0:
                ratios.append(b / a)
        arr = _finite(ratios)
        if arr.size < 2:
            continue
        log_ratio = np.log(arr[arr > 0])
        out[feat] = {
            "n": int(arr.size),
            "mean_ratio": float(arr.mean()),
            "median_ratio": float(np.median(arr)),
            "geometric_mean": float(np.exp(log_ratio.mean())),
            "log_ratio_std": float(log_ratio.std(ddof=1)),
            "p05_ratio": float(np.percentile(arr, 5)),
            "p95_ratio": float(np.percentile(arr, 95)),
            "frac_within_20pct": float(np.mean((arr >= 0.8) & (arr <= 1.25))),
        }
    return out


# --------------------------------------------------------------------------- #
# io
# --------------------------------------------------------------------------- #
def _load_pairs(path: str) -> tuple[list[tuple[str, str, str, str]], list[dict]]:
    pairs = json.load(open(path))
    items = []
    for i, p in enumerate(pairs):
        items.append(("real", f"r{i}", p["real_path"], p["transcript"]))
        items.append(("synthetic", f"s{i}", p["syn_path"], p["transcript"]))
    return items, pairs


def _load_manifests(real_manifest: str, synth_glob: str) -> list[tuple[str, str, str, str]]:
    items = []
    for row in csv.DictReader(open(real_manifest)):
        items.append(("real", row["utt_id"], row["audio_path"], row["transcript"]))
    for path in sorted(glob.glob(synth_glob)):
        for row in csv.DictReader(open(path)):
            items.append(("synthetic", row["utt_id"], row["audio_path"], row["transcript"]))
    return items


def _markdown(comps: list[Comparison], ratios: dict, title: str) -> str:
    lines = [f"# Prosodic similarity: {title}", ""]
    lines.append("Cohen's d is synthetic minus real, in pooled standard deviations. "
                 "|d| < 0.2 is a negligible difference, > 0.8 is large. "
                 "KS p < 0.05 means the two distributions are distinguishable.")
    lines.append("")
    lines.append("| Feature | Real (mean±sd) | Synthetic (mean±sd) | Cohen's d | KS | p |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for c in sorted(comps, key=lambda x: -abs(x.cohens_d)):
        lines.append(
            f"| {c.feature} | {c.real_mean:.3f}±{c.real_std:.3f} | "
            f"{c.syn_mean:.3f}±{c.syn_std:.3f} | {c.cohens_d:+.2f} | "
            f"{c.ks_stat:.3f} | {c.ks_p:.2e} |"
        )
    if ratios:
        lines += ["", "## Per-sentence synthetic/real ratios", ""]
        lines.append("A model that tracks the patient's pace has geometric mean near 1.0 "
                     "*and* a small log-ratio spread. A wide spread means the pace is "
                     "uncontrolled, not matched.")
        lines.append("")
        lines.append("| Feature | n | geo-mean | log-ratio sd | p05 | p95 | within ±20% |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for feat, r in ratios.items():
            lines.append(
                f"| {feat} | {r['n']} | {r['geometric_mean']:.3f} | {r['log_ratio_std']:.3f} | "
                f"{r['p05_ratio']:.2f} | {r['p95_ratio']:.2f} | {100 * r['frac_within_20pct']:.1f}% |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", help="pairs json from pair_runs.py (enables ratio analysis)")
    ap.add_argument("--real-manifest")
    ap.add_argument("--synth-metadata", help="glob for synthetic metadata csvs")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=0, help="cap utterances per group (0 = all)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--title", default="")
    args = ap.parse_args()

    pairs = []
    if args.pairs:
        items, pairs = _load_pairs(args.pairs)
    elif args.real_manifest and args.synth_metadata:
        items = _load_manifests(args.real_manifest, args.synth_metadata)
    else:
        ap.error("provide --pairs, or both --real-manifest and --synth-metadata")

    if args.limit:
        capped, seen = [], {"real": 0, "synthetic": 0}
        for it in items:
            if seen[it[0]] < args.limit:
                capped.append(it)
                seen[it[0]] += 1
        items = capped

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"extracting features from {len(items)} files with {args.workers} workers", flush=True)

    # Threads, not processes. librosa's heavy kernels (pyin is numba-jitted, the STFTs
    # are FFT calls) release the GIL, and a process pool here died on the compute nodes
    # with a bare BrokenProcessPool regardless of fork or spawn.
    # Warm the numba JIT once up front so concurrent workers do not all race to compile.
    print("warming numba jit", flush=True)
    _extract_job(items[0])

    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(_extract_job, items), 1):
            rows.append(row)
            if i % 100 == 0:
                print(f"  {i}/{len(items)}", flush=True)

    fields = ["group", "utt_id", "audio_path", "transcript", "error"] + FEATURES
    with open(os.path.join(args.out_dir, "per_utterance.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    real_rows = [r for r in rows if r["group"] == "real"]
    syn_rows = [r for r in rows if r["group"] == "synthetic"]
    comps = compare(real_rows, syn_rows)
    by_path = {r["audio_path"]: r for r in rows}
    ratios = paired_ratios(pairs, by_path) if pairs else {}

    title = args.title or os.path.basename(args.out_dir.rstrip("/"))
    json.dump(
        {
            "title": title,
            "n_real": len(real_rows),
            "n_synthetic": len(syn_rows),
            "comparisons": [c.__dict__ for c in comps],
            "paired_ratios": ratios,
        },
        open(os.path.join(args.out_dir, "summary.json"), "w"),
        indent=2,
    )
    md = _markdown(comps, ratios, title)
    open(os.path.join(args.out_dir, "summary.md"), "w").write(md)
    print(md)


if __name__ == "__main__":
    sys.exit(main())
