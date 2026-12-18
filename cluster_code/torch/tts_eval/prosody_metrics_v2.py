"""CPU-only prosodic / rhythmic comparison of real patient speech vs Higgs synthetic speech.

Answers "does the synthetic speech match the patient's tone, pace and rhythm" with
distribution-level statistics rather than downstream WER.

Version 2 changes (all motivated by problems found in v1):

  * Spectral features (centroid, flatness, tilt, zcr) are measured on speech frames only.
    v1 averaged over the whole clip, so the noise floor in pauses leaked into them.
  * A "synthetic_degraded" group re-measures every synthetic clip after adding noise taken
    from a real patient clip at that clip's own SNR, to test whether a gap comes from the
    recording channel rather than the voice. Caveat found in testing: on the patient data the
    real clips have DEEPER silences than the synthetic ones (channel_range_db 65 vs 48 dB), so
    adding real-style noise moves the synthetic clips the wrong way. The degraded column is
    kept as a check, and channel_range_db shows whether it resembles the real recordings.
  * dynamic_range_db is no longer a quality metric (it measures the noise floor, not speech);
    it survives as channel_range_db, a check row for the degradation.
  * Prolongation and repetition heuristics (prolong_*, repeat_frac) for the "patterns" question.
  * A real-vs-real baseline: the same comparison between two halves of the real clips,
    split by recording session where one is known. This is the yardstick for every d.
  * The reference clip(s) Higgs was conditioned on are measured too (--references-csv), so a
    pitch gap can be traced to the reference and not blamed on the model.
  * Work can be split into shards (--shard/--num-shards) and merged later (--merge), so a
    large run can be chained as a Slurm array instead of one long job.

Usage
-----
    # one shot
    python prosody_metrics.py --real-manifest R/manifests/real_manifest.csv \
        --synth-metadata 'R/synthetic/metadata/*.csv' --references-csv R/manifests/references.csv \
        --out-dir out/run

    # sharded
    python prosody_metrics.py ... --out-dir out/run --shard 3 --num-shards 16
    python prosody_metrics.py ... --out-dir out/run --merge

    # paired (needs a pairs json from pair_runs.py; adds per-sentence ratios)
    python prosody_metrics.py --pairs pairs_patient_base.json --out-dir out/patient_base
"""
from __future__ import annotations

import os

# One thread per worker; parallelism comes from the pool, and oversubscribing BLAS on top
# of it only causes contention.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import glob
import hashlib
import json
import math
import multiprocessing as mp
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

SR = 16000
FRAME = 400           # 25 ms
HOP = 160             # 10 ms
NFFT = 512            # 32 ms, for every spectral feature so all are frame-aligned
PAUSE_MIN_SEC = 0.15
F0_MIN = 50.0
F0_MAX = 400.0
PROLONG_MIN_FRAMES = 25      # 250 ms of steady voiced sound
PROLONG_FLUX_RATIO = 0.85    # steady = spectral change below 85% of the clip's own median
REPEAT_MIN_LAG_STEPS = 3     # windows step 100 ms, so >= 300 ms apart (never overlapping)
REPEAT_SIM = 0.7
PROFILE_POOL = 60            # real clips to borrow channel noise from
MIN_CLIP_SEC = 0.3           # shorter clips are dropped from every statistic (see drop_short)
# PROLONG_FLUX_RATIO and REPEAT_SIM were set by calibration on 120 real + 120 synthetic clips
# (calib.py), choosing the loosest setting at which the heuristic is neither dead nor
# saturated: at 0.5 / 0.85 the two measures were ~0 on every clip, at flux ratio 1.0 "steady"
# covers half the frames by definition. They were NOT tuned to separate real from synthetic.

FEATURES = [
    "duration_sec", "speaking_rate_wps", "articulation_rate_wps", "voiced_fraction",
    "pause_count", "pause_total_sec", "pause_ratio", "mean_pause_sec",
    "f0_mean_hz", "f0_std_semitones", "f0_range_semitones", "f0_slope_abs_st_per_sec",
    "rms_mean_db", "rms_std_db",
    "spectral_centroid_hz", "spectral_tilt_db_per_khz", "spectral_flatness", "zcr",
    "syllable_rate_hz", "modulation_depth", "envelope_npvi",
    "prolong_count", "prolong_frac", "prolong_max_sec", "repeat_frac",
    "channel_range_db",   # CHECK ROW, not a quality metric: p95-p5 of frame energy, i.e. the noise floor
]
# Features that come from the pyin pitch track. The degraded group reuses the clean
# clip's values for these: added noise would only make pyin fail, which says nothing
# about the voice.
F0_DERIVED = ["f0_mean_hz", "f0_std_semitones", "f0_range_semitones", "f0_slope_abs_st_per_sec",
              "prolong_count", "prolong_frac", "prolong_max_sec", "repeat_frac"]
KEY_FEATURES = ["f0_mean_hz", "f0_slope_abs_st_per_sec", "articulation_rate_wps", "pause_count",
                "envelope_npvi", "spectral_flatness", "prolong_frac", "repeat_frac"]
# One severity label per TORGO speaker, from the pipeline config. The zero-shot run's manifest
# uses a coarse two-level label (M05 "mild") while the later runs use these finer ones
# (M05 "Moderate"), so without this the per-severity view would differ between runs.
SEVERITY = {"F01": "Moderate-Severe", "F03": "Mild", "F04": "Mild", "M01": "Moderate-Severe",
            "M02": "Moderate-Severe", "M03": "Mild", "M04": "Severe", "M05": "Moderate"}
META = ["group", "utt_id", "audio_path", "transcript", "speaker", "severity", "session", "error"]


# --------------------------------------------------------------------------- #
# feature extraction
# --------------------------------------------------------------------------- #
def _load(path: str) -> np.ndarray:
    import librosa

    wav, _ = librosa.load(path, sr=SR, mono=True)
    return wav.astype(np.float32)


def _db(x: np.ndarray, floor: float = 1e-10) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(x, floor))


def _speech_mask(rms_db: np.ndarray) -> np.ndarray:
    """Energy VAD relative to the utterance's own peak, so it is robust to level
    differences between a 24 kHz TTS render and a phone-recorded patient clip."""
    if rms_db.size == 0:
        return np.zeros(0, dtype=bool)
    return rms_db > (np.percentile(rms_db, 95) - 30.0)


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """(start, length) of each run of True."""
    out, start = [], None
    for i, v in enumerate(flags):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i - start))
            start = None
    if start is not None:
        out.append((start, len(flags) - start))
    return out


def _pause_stats(mask: np.ndarray, hop_sec: float) -> tuple[int, float, float]:
    """Silences strictly inside the utterance; leading/trailing silence is excluded so a
    TTS model padding its output does not read as a pause."""
    if not mask.any():
        return 0, 0.0, 0.0
    first, last = int(np.argmax(mask)), len(mask) - 1 - int(np.argmax(mask[::-1]))
    interior = mask[first : last + 1]
    pauses = [n for _, n in _runs(~interior) if n * hop_sec >= PAUSE_MIN_SEC]
    return len(pauses), sum(pauses) * hop_sec, float(len(interior) * hop_sec)


def _envelope_rhythm(wav: np.ndarray) -> tuple[float, float, float]:
    """Syllable-rate proxies from the amplitude envelope: no forced alignment needed, so it
    works on synthetic audio whose phone content may not match the text.
    Returns (syllable_rate_hz, modulation_depth, envelope_npvi)."""
    import scipy.signal as sps

    if wav.size < SR // 4:
        return float("nan"), float("nan"), float("nan")
    env = np.abs(sps.hilbert(wav))
    ds = 80  # 16000 / 80 = 200 Hz
    env = sps.decimate(env, ds, ftype="fir", zero_phase=True)
    env_sr = SR / ds
    b, a = sps.butter(4, 16.0 / (env_sr / 2), btype="low")
    env = np.maximum(sps.filtfilt(b, a, env), 0.0)
    if env.max() <= 0:
        return float("nan"), float("nan"), float("nan")
    depth = float(env.std() / (env.mean() + 1e-10))
    # Peak counting, not the argmax of the modulation spectrum: that PSD decays
    # monotonically, so its peak pinned to the band edge and every clip read 2.0 Hz.
    peaks, _ = sps.find_peaks(env, height=env.max() * 0.15, distance=int(env_sr * 0.08))
    rate = float(len(peaks) / (len(env) / env_sr)) if len(env) else float("nan")
    if len(peaks) < 3:
        return rate, depth, float("nan")
    iv = np.diff(peaks) / env_sr
    pairs = [abs(x - y) / ((x + y) / 2.0) for x, y in zip(iv[:-1], iv[1:]) if (x + y) > 0]
    return rate, depth, float(100.0 * np.mean(pairs)) if pairs else float("nan")


def _f0_track(wav: np.ndarray) -> np.ndarray:
    import librosa

    f0, _, _ = librosa.pyin(wav, fmin=F0_MIN, fmax=F0_MAX, sr=SR, frame_length=1024, hop_length=HOP)
    return f0


def _prolongation(logmel: np.ndarray, voiced: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
    """Stretches of steady voiced sound. 'Steady' is defined against the clip's own median
    spectral change, which keeps it comparable across recording channels.
    Heuristic, not validated against annotation; see spotcheck.csv."""
    T = min(logmel.shape[1], len(voiced), len(mask))
    if T < PROLONG_MIN_FRAMES * 2:
        return float("nan"), float("nan"), float("nan")
    flux = np.sqrt(np.mean(np.diff(logmel[:, :T], axis=1) ** 2, axis=0))
    flux = np.concatenate([[flux[0]], flux])
    flux = np.convolve(flux, np.ones(3) / 3.0, mode="same")
    speech_voiced = voiced[:T] & mask[:T]
    if not speech_voiced.any():
        return 0.0, 0.0, 0.0
    med = float(np.median(flux[mask[:T]])) if mask[:T].any() else float(np.median(flux))
    steady = speech_voiced & (flux < PROLONG_FLUX_RATIO * med)
    runs = [n for _, n in _runs(steady) if n >= PROLONG_MIN_FRAMES]
    total = float(sum(runs))
    return float(len(runs)), total / float(speech_voiced.sum()), (max(runs) * HOP / SR if runs else 0.0)


def _repetition(logmel: np.ndarray, voiced: np.ndarray, mask: np.ndarray) -> float:
    """Fraction of 200 ms speech windows that closely repeat a window >= 300 ms away.
    Steady (prolonged) windows are excluded, otherwise a held vowel would match itself.
    A long clip has more chances of a coincidental repeat, so compare like with like."""
    import librosa

    mfcc = librosa.feature.mfcc(S=logmel * (10.0 / np.log(10.0)), n_mfcc=13)[1:]
    T = min(mfcc.shape[1], len(mask))
    seg_n = T // 5
    if seg_n < 12:
        return float("nan")
    seg = mfcc[:, : seg_n * 5].reshape(mfcc.shape[0], seg_n, 5).mean(axis=2)
    seg = (seg - seg.mean(axis=1, keepdims=True)) / (seg.std(axis=1, keepdims=True) + 1e-6)
    W, step = 4, 2
    starts = list(range(0, seg_n - W + 1, step))
    if len(starts) < REPEAT_MIN_LAG_STEPS + 2:
        return float("nan")
    vecs = np.stack([seg[:, s : s + W].ravel() for s in starts])
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
    frame_mask = mask[: seg_n * 5].reshape(seg_n, 5).mean(axis=1) > 0.8
    valid = np.array([frame_mask[s : s + W].all() for s in starts])
    if valid.sum() < 4:
        return float("nan")
    sim = vecs @ vecs.T
    idx = np.arange(len(starts))
    sim[np.abs(idx[:, None] - idx[None, :]) < REPEAT_MIN_LAG_STEPS] = -1.0
    sim[:, ~valid] = -1.0
    best = sim[valid].max(axis=1)
    return float(np.mean(best >= REPEAT_SIM))


def features(wav: np.ndarray, transcript: str, f0: np.ndarray | None = None) -> dict[str, float]:
    """All features for one clip. Pass `f0` to reuse a pitch track (the degraded copy of a
    clip reuses the clean clip's, see F0_DERIVED)."""
    import librosa

    out = {k: float("nan") for k in FEATURES}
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

    speech_db = rms_db[mask] if mask.any() else rms_db
    out["rms_mean_db"] = float(np.mean(speech_db))
    out["rms_std_db"] = float(np.std(speech_db))
    out["channel_range_db"] = float(np.percentile(rms_db, 95) - np.percentile(rms_db, 5))

    # Spectral features on speech frames only.
    S = np.abs(librosa.stft(wav, n_fft=NFFT, hop_length=HOP))
    T = min(S.shape[1], len(mask))
    sel = mask[:T] if mask[:T].any() else np.ones(T, dtype=bool)
    Ssel = S[:, :T][:, sel]
    freqs = librosa.fft_frequencies(sr=SR, n_fft=NFFT)
    out["spectral_centroid_hz"] = float(np.mean(librosa.feature.spectral_centroid(S=Ssel, freq=freqs)))
    out["spectral_flatness"] = float(np.mean(librosa.feature.spectral_flatness(S=Ssel)))
    zc = librosa.feature.zero_crossing_rate(wav, frame_length=NFFT, hop_length=HOP)[0][:T]
    out["zcr"] = float(np.mean(zc[sel[: len(zc)]])) if len(zc) else float("nan")
    band = (freqs >= 100) & (freqs <= 6000)
    out["spectral_tilt_db_per_khz"] = float(
        np.polyfit(freqs[band] / 1000.0, _db(Ssel.mean(axis=1)[band]), 1)[0]
    )
    out["syllable_rate_hz"], out["modulation_depth"], out["envelope_npvi"] = _envelope_rhythm(wav)

    # Pitch and everything derived from the voiced track.
    try:
        if f0 is None:
            f0 = _f0_track(wav)
        finite = np.isfinite(f0)
        f0v = f0[finite]
        if f0v.size >= 3:
            st = 12.0 * np.log2(np.maximum(f0v, 1e-6) / float(np.median(f0v)))
            out["f0_mean_hz"] = float(np.mean(f0v))
            out["f0_std_semitones"] = float(np.std(st))
            out["f0_range_semitones"] = float(np.percentile(st, 95) - np.percentile(st, 5))
            # Mean, not median, of the frame-to-frame step: pyin quantises f0 onto a grid,
            # so the median step collapses onto one grid value for every clip.
            out["f0_slope_abs_st_per_sec"] = float(np.mean(np.abs(np.diff(st))) / hop_sec)
        mel = librosa.feature.melspectrogram(S=S**2, sr=SR, n_mels=40)
        logmel = np.log(mel + 1e-8)
        out["prolong_count"], out["prolong_frac"], out["prolong_max_sec"] = _prolongation(logmel, finite, mask)
        out["repeat_frac"] = _repetition(logmel, finite, mask)
    except Exception:
        pass
    out["_f0"] = f0
    return out


# --------------------------------------------------------------------------- #
# recording-channel degradation
# --------------------------------------------------------------------------- #
_PROFILE_PATHS: list[str] = []
_PROFILE_CACHE: dict[str, tuple[np.ndarray, float] | None] = {}


def _init_worker(paths: list[str]) -> None:
    global _PROFILE_PATHS
    _PROFILE_PATHS = paths


def _channel_profile(path: str):
    """(noise samples, SNR dB) of a real clip: the quietest 15% of its frames are taken as
    its noise floor, the speech frames as its signal."""
    if path in _PROFILE_CACHE:
        return _PROFILE_CACHE[path]
    import librosa

    prof = None
    try:
        wav = _load(path)
        rms = librosa.feature.rms(y=wav, frame_length=FRAME, hop_length=HOP)[0]
        mask = _speech_mask(_db(rms))
        if mask.sum() >= 10 and (~mask).sum() >= 10:
            quiet = np.argsort(rms)[: max(10, int(0.15 * len(rms)))]
            noise = np.concatenate([wav[i * HOP : i * HOP + HOP] for i in sorted(quiet)])
            p_n = float(np.mean(noise**2)) + 1e-12
            p_s = float(np.mean(rms[mask] ** 2)) + 1e-12
            prof = (noise.astype(np.float32), 10.0 * math.log10(p_s / p_n))
    except Exception:
        prof = None
    _PROFILE_CACHE[path] = prof
    return prof


def degrade(wav: np.ndarray, key: str) -> np.ndarray | None:
    """Add a real clip's noise floor to `wav` at that clip's SNR. The real clip is picked
    from the pool by hashing `key`, so a rerun degrades each clip identically."""
    import librosa

    if not _PROFILE_PATHS:
        return None
    h = int(hashlib.md5(key.encode()).hexdigest(), 16)
    prof = _channel_profile(_PROFILE_PATHS[h % len(_PROFILE_PATHS)])
    if prof is None:
        return None
    noise, snr_db = prof
    rms = librosa.feature.rms(y=wav, frame_length=FRAME, hop_length=HOP)[0]
    mask = _speech_mask(_db(rms))
    p_s = float(np.mean(rms[mask] ** 2)) if mask.any() else float(np.mean(wav**2))
    reps = int(math.ceil(len(wav) / len(noise))) + 1
    off = h % len(noise)
    n = np.tile(noise, reps)[off : off + len(wav)]
    n = n * math.sqrt(p_s / (10 ** (snr_db / 10.0)) / (float(np.mean(n**2)) + 1e-20))
    return (wav + n).astype(np.float32)


def _extract_job(item: dict) -> list[dict]:
    """One input clip -> one row, or two for synthetic (clean + degraded)."""
    base = {k: item.get(k, "") for k in META if k != "error"}
    rows = []
    try:
        wav = _load(item["audio_path"])
        if wav.size == 0:
            raise ValueError("empty")
        clean = features(wav, item["transcript"])
        f0 = clean.pop("_f0", None)
        rows.append({**base, **clean, "error": ""})
        if item["group"] == "synthetic":
            noisy = degrade(wav, item["audio_path"])
            if noisy is not None:
                d = features(noisy, item["transcript"], f0=f0 if f0 is not None else np.array([]))
                d.pop("_f0", None)
                # The pitch-derived features were carried over from the clean clip.
                for k in F0_DERIVED:
                    d[k] = clean[k]
                rows.append({**base, **d, "group": "synthetic_degraded", "error": ""})
    except Exception as exc:  # one bad render must not take down the whole sweep
        rows = [{**base, **{k: float("nan") for k in FEATURES}, "error": f"{type(exc).__name__}: {exc}"}]
    return rows


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def _finite(values) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


@dataclass
class Cmp:
    a_mean: float
    a_std: float
    b_mean: float
    b_std: float
    d: float
    ks: float
    p: float
    n_a: int
    n_b: int


def compare_feature(rows_a: list[dict], rows_b: list[dict], feat: str) -> Cmp | None:
    """Cohen's d is b minus a in pooled standard deviations."""
    from scipy import stats

    a = _finite([r.get(feat, float("nan")) for r in rows_a])
    b = _finite([r.get(feat, float("nan")) for r in rows_b])
    if a.size < 3 or b.size < 3:
        return None
    pooled = math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2.0)
    d = (b.mean() - a.mean()) / pooled if pooled > 0 else float("nan")
    ks = stats.ks_2samp(a, b)
    return Cmp(float(a.mean()), float(a.std(ddof=1)), float(b.mean()), float(b.std(ddof=1)),
               float(d), float(ks.statistic), float(ks.pvalue), int(a.size), int(b.size))


def real_halves(real_rows: list[dict], seed: int = 0) -> tuple[list[dict], list[dict], str]:
    """Two halves of the real clips, split by recording session where there is more than
    one (which captures session-to-session drift), else at random. Split within each
    speaker so a speaker mix does not masquerade as a difference."""
    rng = random.Random(seed)
    a, b, mode = [], [], "random"
    by_spk: dict[str, list[dict]] = {}
    for r in real_rows:
        by_spk.setdefault(r.get("speaker", ""), []).append(r)
    for rows in by_spk.values():
        sessions = sorted({r.get("session", "") for r in rows if r.get("session", "")})
        if len(sessions) >= 2:
            mode = "session"
            cut = len(sessions) // 2
            first = set(sessions[:cut])
            a += [r for r in rows if r.get("session", "") in first]
            b += [r for r in rows if r.get("session", "") not in first]
        else:
            rows = rows[:]
            rng.shuffle(rows)
            a += rows[: len(rows) // 2]
            b += rows[len(rows) // 2 :]
    return a, b, mode


def paired_ratios(pairs: list[dict], by_path: dict[str, dict]) -> dict[str, dict[str, float]]:
    """Per-sentence synthetic/real ratios. A geometric mean near 1.0 with a wide spread
    means the model lands on the patient's pace on average without tracking it."""
    out = {}
    for feat in ("duration_sec", "speaking_rate_wps", "articulation_rate_wps", "syllable_rate_hz"):
        ratios = []
        for p in pairs:
            a = by_path.get(("real", p["real_path"]), {}).get(feat, float("nan"))
            b = by_path.get(("synthetic", p["syn_path"]), {}).get(feat, float("nan"))
            if np.isfinite(a) and np.isfinite(b) and a > 0:
                ratios.append(b / a)
        arr = _finite(ratios)
        if arr.size < 2:
            continue
        lr = np.log(arr[arr > 0])
        out[feat] = {
            "n": int(arr.size), "geometric_mean": float(np.exp(lr.mean())),
            "log_ratio_std": float(lr.std(ddof=1)),
            "p05_ratio": float(np.percentile(arr, 5)), "p95_ratio": float(np.percentile(arr, 95)),
            "frac_within_20pct": float(np.mean((arr >= 0.8) & (arr <= 1.25))),
        }
    return out


# --------------------------------------------------------------------------- #
# io
# --------------------------------------------------------------------------- #
_DATE = re.compile(r"_(\d{8})_\d{6}")


def _session_of(row: dict) -> str:
    if row.get("session"):
        return row["session"]
    m = _DATE.search(row.get("audio_path", ""))
    return m.group(1) if m else ""


def load_items(args) -> tuple[list[dict], list[dict]]:
    pairs: list[dict] = []
    items: list[dict] = []
    if args.pairs:
        pairs = json.load(open(args.pairs))
    # With manifests, every real and synthetic clip is measured and --pairs only adds the
    # per-sentence ratios. Pairs alone (no manifests) measures just the paired clips.
    if args.pairs and not (args.real_manifest and args.synth_metadata):
        for p in pairs:
            for group, key in (("real", "real_path"), ("synthetic", "syn_path")):
                items.append({"group": group, "utt_id": f"{group[0]}{len(items)}", "audio_path": p[key],
                              "transcript": p["transcript"], "speaker": "patient",
                              "session": _session_of({"audio_path": p[key]}) if group == "real" else ""})
    else:
        severity: dict[str, str] = {}
        for row in csv.DictReader(open(args.real_manifest)):
            severity[row["speaker"]] = row.get("severity", "")
            items.append({"group": "real", "utt_id": row["utt_id"], "audio_path": row["audio_path"],
                          "transcript": row["transcript"], "speaker": row["speaker"],
                          "severity": row.get("severity", ""), "session": _session_of(row)})
        for path in sorted(glob.glob(args.synth_metadata)):
            for row in csv.DictReader(open(path)):
                items.append({"group": "synthetic", "utt_id": row["utt_id"], "audio_path": row["audio_path"],
                              "transcript": row["transcript"], "speaker": row["speaker"],
                              "severity": severity.get(row["speaker"], "")})
    if args.references_csv:
        for row in csv.DictReader(open(args.references_csv)):
            items.append({"group": "reference", "utt_id": f"ref_{row['speaker']}", "audio_path": row["audio_path"],
                          "transcript": row.get("transcript", ""), "speaker": row["speaker"],
                          "severity": row.get("severity", "")})
    for it in items:
        if it.get("speaker") in SEVERITY:
            it["severity"] = SEVERITY[it["speaker"]]
    return items, pairs


def drop_short(rows: list[dict], out_dir: str) -> tuple[list[dict], int]:
    """Drop real/synthetic clips shorter than MIN_CLIP_SEC and record them. TORGO has real
    clips that are effectively empty audio (0.01 s) with a full-sentence transcript, which
    gives speaking rates near 1000 words/s and counts as a 100% word error in WER."""
    keep, dropped = [], []
    for r in rows:
        d = r.get("duration_sec", float("nan"))
        if r["group"] in ("real", "synthetic", "synthetic_degraded") and np.isfinite(d) and d < MIN_CLIP_SEC:
            if r["group"] != "synthetic_degraded":
                dropped.append(r)
        else:
            keep.append(r)
    # A degraded copy of a dropped synthetic clip goes with it.
    gone = {r["audio_path"] for r in dropped}
    keep = [r for r in keep if not (r["group"] == "synthetic_degraded" and r["audio_path"] in gone)]
    with open(os.path.join(out_dir, "excluded_short_clips.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "speaker", "duration_sec", "audio_path"])
        for r in dropped:
            w.writerow([r["group"], r.get("speaker", ""), f"{r['duration_sec']:.4f}", r["audio_path"]])
    return keep, len(dropped)


def _fmt(x: float, digits: int = 3) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x:.{digits}f}"


def build_report(rows: list[dict], pairs: list[dict], title: str, out_dir: str, n_excluded: int = 0) -> str:
    real = [r for r in rows if r["group"] == "real"]
    syn = [r for r in rows if r["group"] == "synthetic"]
    deg = [r for r in rows if r["group"] == "synthetic_degraded"]
    ref = [r for r in rows if r["group"] == "reference"]
    ha, hb, split_mode = real_halves(real)

    md = [f"# Prosodic similarity: {title}", ""]
    md.append(f"real n={len(real)}, synthetic n={len(syn)}, degraded n={len(deg)}, reference n={len(ref)}. "
              f"Real-vs-real baseline splits the real clips by **{split_mode}** "
              f"({len(ha)} vs {len(hb)}). Clips under {MIN_CLIP_SEC}s excluded: {n_excluded} "
              f"(listed in excluded_short_clips.csv).")
    md += ["", "Every d is synthetic minus real in pooled standard deviations. **How to read it:** a synthetic d "
           "is only meaningful next to the real-vs-real d. If two halves of the real clips already differ by "
           "d=0.5, a synthetic d=0.6 is not a finding. The *degraded* column re-measures the synthetic clips "
           "after adding a real clip's noise floor: if d shrinks there, the gap was the recording, not the voice. "
           "Pitch-derived features are carried over unchanged into the degraded column. "
           "`channel_range_db` is a check on the degradation itself (the noise floor): its degraded d "
           "should be near 0, otherwise the degraded column does not resemble the real recordings.", ""]
    md.append("| Feature | Real mean | Synth mean | d synth | d degraded | d real-vs-real | KS synth | reference |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    table = {}
    for feat in FEATURES:
        c = compare_feature(real, syn, feat)
        if c is None:
            continue
        cd = compare_feature(real, deg, feat)
        rr = compare_feature(ha, hb, feat)
        rv = _finite([r.get(feat, float("nan")) for r in ref])
        table[feat] = {"synth": c.__dict__, "degraded": cd.__dict__ if cd else None,
                       "real_vs_real": rr.__dict__ if rr else None,
                       "reference_mean": float(rv.mean()) if rv.size else None}
        md.append(f"| {feat} | {_fmt(c.a_mean)} | {_fmt(c.b_mean)} | {c.d:+.2f} | "
                  f"{('%+.2f' % cd.d) if cd else '-'} | {('%+.2f' % rr.d) if rr else '-'} | {c.ks:.2f} | "
                  f"{_fmt(float(rv.mean())) if rv.size else '-'} |")

    speakers = sorted({r["speaker"] for r in real if r.get("speaker")})
    if len(speakers) >= 2:
        md += ["", "## Per speaker (d synth vs real; n real / n synth)", ""]
        md.append("| Speaker | Severity | n | " + " | ".join(KEY_FEATURES) + " |")
        md.append("|---|---|---:|" + "---:|" * len(KEY_FEATURES))
        for spk in speakers:
            rs = [r for r in real if r["speaker"] == spk]
            ss = [r for r in syn if r["speaker"] == spk]
            sev = next((r["severity"] for r in rs if r.get("severity")), "")
            cells = []
            for feat in KEY_FEATURES:
                c = compare_feature(rs, ss, feat)
                cells.append("-" if c is None else f"{c.d:+.2f}")
            md.append(f"| {spk} | {sev} | {len(rs)}/{len(ss)} | " + " | ".join(cells) + " |")
        md.append("")
        md.append("Speakers with few real clips give noisy d values; check the n column before reading a row.")

    ratios = {}
    if pairs:
        by_path = {(r["group"], r["audio_path"]): r for r in rows}
        ratios = paired_ratios(pairs, by_path)
        md += ["", "## Per-sentence synthetic/real ratios", "",
               "| Feature | n | geo-mean | log-ratio sd | p05 | p95 | within ±20% |", "|---|---:|---:|---:|---:|---:|---:|"]
        for feat, r in ratios.items():
            md.append(f"| {feat} | {r['n']} | {r['geometric_mean']:.3f} | {r['log_ratio_std']:.3f} | "
                      f"{r['p05_ratio']:.2f} | {r['p95_ratio']:.2f} | {100 * r['frac_within_20pct']:.1f}% |")

    # Clips to listen to when judging whether the prolongation / repetition heuristics fire
    # on anything real. Without ground truth annotation this is the only validation there is.
    with open(os.path.join(out_dir, "spotcheck.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["feature", "group", "rank", "value", "audio_path"])
        for feat in ("prolong_frac", "repeat_frac"):
            for grp, grows in (("real", real), ("synthetic", syn)):
                top = sorted((r for r in grows if np.isfinite(r.get(feat, float("nan")))),
                             key=lambda r: -r[feat])[:8]
                for i, r in enumerate(top, 1):
                    w.writerow([feat, grp, i, f"{r[feat]:.3f}", r["audio_path"]])

    json.dump({"title": title, "split_mode": split_mode, "features": table, "paired_ratios": ratios},
              open(os.path.join(out_dir, "summary.json"), "w"), indent=2)
    text = "\n".join(md) + "\n"
    open(os.path.join(out_dir, "summary.md"), "w").write(text)
    return text


def _to_float(row: dict) -> dict:
    for k in FEATURES:
        try:
            row[k] = float(row[k])
        except (KeyError, TypeError, ValueError):
            row[k] = float("nan")
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs")
    ap.add_argument("--real-manifest")
    ap.add_argument("--synth-metadata", help="glob for synthetic metadata csvs")
    ap.add_argument("--references-csv")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--executor", choices=["process", "thread"], default="process")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--merge", action="store_true", help="merge shard csvs and write the report")
    ap.add_argument("--limit", type=int, default=0, help="cap clips per group (smoke tests)")
    ap.add_argument("--title", default="")
    args = ap.parse_args()
    if not args.pairs and not (args.real_manifest and args.synth_metadata):
        ap.error("provide --pairs, or both --real-manifest and --synth-metadata")

    os.makedirs(args.out_dir, exist_ok=True)
    items, pairs = load_items(args)
    title = args.title or os.path.basename(args.out_dir.rstrip("/"))
    fields = META + FEATURES

    if args.merge:
        rows = []
        shards = sorted(glob.glob(os.path.join(args.out_dir, "per_utterance.shard*.csv")))
        if not shards:
            # num_shards == 1 writes straight to per_utterance.csv (no shard suffix) and the
            # single shard task already self-merged and wrote the report; a standalone --merge
            # here is a harmless no-op rerun, not a real merge.
            single = os.path.join(args.out_dir, "per_utterance.csv")
            if args.num_shards == 1 and os.path.exists(single):
                print(f"num-shards=1: {single} already complete, nothing to merge", flush=True)
                rows = [_to_float(r) for r in csv.DictReader(open(single))]
                print(build_report([r for r in rows if not r.get("error")], pairs, title, args.out_dir))
                return
            sys.exit(f"no shard files in {args.out_dir}")
        if args.num_shards > 1 and len(shards) != args.num_shards:
            sys.exit(f"expected {args.num_shards} shard files in {args.out_dir}, found {len(shards)}")
        for path in shards:
            rows += [_to_float(r) for r in csv.DictReader(open(path))]
        print(f"merged {len(rows)} rows from {len(shards)} shards", flush=True)
        # Degraded copies are legitimately fewer than synthetic clips (a borrowed noise clip can
        # be unusable), so only the non-degraded rows are compared with the expected count.
        got = sum(1 for r in rows if r["group"] != "synthetic_degraded")
        if got < len(items):
            print(f"WARNING: expected {len(items)} rows, got {got}; some shards may be missing", flush=True)
        with open(os.path.join(args.out_dir, "per_utterance.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        good, n_short = drop_short([r for r in rows if not r.get("error")], args.out_dir)
        print(f"excluded {n_short} clips shorter than {MIN_CLIP_SEC}s", flush=True)
        print(build_report(good, pairs, title, args.out_dir, n_short))
        return

    if args.limit:
        seen: dict[str, int] = {}
        capped = []
        for it in items:
            if seen.get(it["group"], 0) < args.limit:
                capped.append(it)
                seen[it["group"]] = seen.get(it["group"], 0) + 1
        items = capped

    # Channel-noise pool: a fixed, evenly spaced sample of the real clips.
    real_paths = [it["audio_path"] for it in items if it["group"] == "real"]
    stride = max(1, len(real_paths) // PROFILE_POOL)
    pool = real_paths[::stride][:PROFILE_POOL]

    # Deterministic shuffle before striding so every shard gets a similar mix of clip lengths.
    order = sorted(range(len(items)), key=lambda i: hashlib.md5(items[i]["audio_path"].encode()).hexdigest())
    mine = [items[i] for i in order[args.shard :: args.num_shards]]
    print(f"shard {args.shard}/{args.num_shards}: {len(mine)} of {len(items)} clips, "
          f"{args.workers} {args.executor} workers, channel pool {len(pool)}", flush=True)

    if args.executor == "process":
        pool_exec = ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn"),
                                        initializer=_init_worker, initargs=(pool,))
    else:
        _init_worker(pool)
        pool_exec = ThreadPoolExecutor(max_workers=args.workers)

    rows = []
    with pool_exec as ex:
        for i, out in enumerate(ex.map(_extract_job, mine, chunksize=4), 1):
            rows += out
            if i % 100 == 0:
                print(f"  {i}/{len(mine)}", flush=True)

    name = (f"per_utterance.shard{args.shard:03d}of{args.num_shards:03d}.csv"
            if args.num_shards > 1 else "per_utterance.csv")
    with open(os.path.join(args.out_dir, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    bad = sum(1 for r in rows if r.get("error"))
    print(f"wrote {name}: {len(rows)} rows, {bad} errors", flush=True)
    if args.num_shards == 1:
        clean, n_short = drop_short([r for r in rows if not r.get("error")], args.out_dir)
        print(build_report(clean, pairs, title, args.out_dir, n_short))


if __name__ == "__main__":
    sys.exit(main())
