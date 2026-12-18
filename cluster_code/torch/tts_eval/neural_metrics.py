"""Speaker-similarity and intelligibility metrics for real vs synthetic patient speech.

Reproduces the objective assessment of Anuprabha et al., Interspeech 2025
("Fairness in Dysarthric Speech Synthesis"), adapted from F5-TTS to Higgs Audio v2:

  * WER / CER via HuBERT-large-ls960-ft, the paper's intelligibility model.
  * dWER / dCER = (real patient error) - (synthetic error).  A large positive value
    means the TTS "cured" the patient: the synthetic speech is far more intelligible
    than the speech it is supposed to be imitating, which is the paper's central
    finding for mid and high severity speakers.
  * SIM-o, cosine similarity between speaker embeddings.  Computed against both the
    reference prompt Higgs was conditioned on and the centroid of the real patient
    pool, since the two answer different questions (did cloning work at all, vs does
    the output sit inside the patient's real voice distribution).

Usage
-----
    python neural_metrics.py --pairs pairs_patient_base.json --out-dir out/patient_base
    python neural_metrics.py --real-manifest ... --synth-metadata '.../*.csv' --out-dir ...
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import unicodedata

import numpy as np
import torch

SR = 16000
ASR_MODEL = "facebook/hubert-large-ls960-ft"
SV_MODEL = "microsoft/wavlm-base-plus-sv"
MAX_SEC = 30.0


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).upper()
    text = re.sub(r"[^A-Z' ]+", " ", text)
    return " ".join(text.split())


def _load(path: str) -> np.ndarray:
    import librosa

    wav, _ = librosa.load(path, sr=SR, mono=True)
    return wav[: int(MAX_SEC * SR)].astype(np.float32)


class Scorer:
    def __init__(self, device: str):
        from transformers import (
            AutoFeatureExtractor,
            HubertForCTC,
            Wav2Vec2Processor,
            WavLMForXVector,
        )

        self.device = device
        self.asr_proc = Wav2Vec2Processor.from_pretrained(ASR_MODEL)
        self.asr = HubertForCTC.from_pretrained(ASR_MODEL).to(device).eval()
        self.sv_fe = AutoFeatureExtractor.from_pretrained(SV_MODEL)
        self.sv = WavLMForXVector.from_pretrained(SV_MODEL).to(device).eval()

    @torch.inference_mode()
    def transcribe(self, wav: np.ndarray) -> str:
        inputs = self.asr_proc(wav, sampling_rate=SR, return_tensors="pt").to(self.device)
        logits = self.asr(**inputs).logits
        ids = torch.argmax(logits, dim=-1)
        return self.asr_proc.batch_decode(ids)[0]

    @torch.inference_mode()
    def embed(self, wav: np.ndarray) -> np.ndarray:
        inputs = self.sv_fe(wav, sampling_rate=SR, return_tensors="pt").to(self.device)
        emb = self.sv(**inputs).embeddings
        emb = torch.nn.functional.normalize(emb, dim=-1)
        return emb.squeeze(0).float().cpu().numpy()


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


def score_items(scorer: Scorer, items: list[tuple[str, str, str, str]]) -> list[dict]:
    import jiwer

    rows = []
    for i, (group, uid, path, transcript) in enumerate(items, 1):
        ref = normalize(transcript)
        row = {"group": group, "utt_id": uid, "audio_path": path, "transcript": transcript}
        try:
            wav = _load(path)
            hyp = normalize(scorer.transcribe(wav))
            row["hypothesis"] = hyp
            row["wer"] = float(jiwer.wer(ref, hyp)) if ref else float("nan")
            row["cer"] = float(jiwer.cer(ref, hyp)) if ref else float("nan")
            row["_emb"] = scorer.embed(wav)
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
        if i % 50 == 0:
            print(f"  scored {i}/{len(items)}", flush=True)
    return rows


def _load_pairs(path: str):
    pairs = json.load(open(path))
    items = []
    for i, p in enumerate(pairs):
        items.append(("real", f"r{i}", p["real_path"], p["transcript"]))
        items.append(("synthetic", f"s{i}", p["syn_path"], p["transcript"]))
    return items, pairs


def _load_manifests(real_manifest: str, synth_glob: str):
    items, ref_paths = [], set()
    for row in csv.DictReader(open(real_manifest)):
        items.append(("real", row["utt_id"], row["audio_path"], row["transcript"]))
    for path in sorted(glob.glob(synth_glob)):
        for row in csv.DictReader(open(path)):
            items.append(("synthetic", row["utt_id"], row["audio_path"], row["transcript"]))
            if row.get("reference_audio_path"):
                ref_paths.add(row["reference_audio_path"])
    return items, sorted(ref_paths)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs")
    ap.add_argument("--real-manifest")
    ap.add_argument("--synth-metadata")
    ap.add_argument("--reference-audio", nargs="*", default=[],
                    help="reference prompt wav(s) Higgs was conditioned on")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--title", default="")
    args = ap.parse_args()

    pairs, ref_paths = [], list(args.reference_audio)
    if args.pairs:
        items, pairs = _load_pairs(args.pairs)
    elif args.real_manifest and args.synth_metadata:
        items, discovered = _load_manifests(args.real_manifest, args.synth_metadata)
        ref_paths = ref_paths or discovered
    else:
        ap.error("provide --pairs, or both --real-manifest and --synth-metadata")

    if args.limit:
        capped, seen = [], {"real": 0, "synthetic": 0}
        for it in items:
            if seen[it[0]] < args.limit:
                capped.append(it)
                seen[it[0]] += 1
        items = capped

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  items={len(items)}  references={len(ref_paths)}", flush=True)
    os.makedirs(args.out_dir, exist_ok=True)

    scorer = Scorer(device)
    rows = score_items(scorer, items)

    real = [r for r in rows if r["group"] == "real" and "_emb" in r]
    syn = [r for r in rows if r["group"] == "synthetic" and "_emb" in r]
    if not real or not syn:
        raise SystemExit("no scorable audio in one of the groups")

    real_centroid = np.mean([r["_emb"] for r in real], axis=0)
    ref_embs = []
    for p in ref_paths:
        try:
            ref_embs.append(scorer.embed(_load(p)))
        except Exception as exc:
            print(f"  reference embed failed for {p}: {exc}", flush=True)
    ref_centroid = np.mean(ref_embs, axis=0) if ref_embs else None

    for r in rows:
        if "_emb" not in r:
            continue
        r["simo_vs_real_centroid"] = cosine(r["_emb"], real_centroid)
        if ref_centroid is not None:
            r["simo_vs_reference"] = cosine(r["_emb"], ref_centroid)

    # Real-vs-real similarity is the ceiling: no synthetic clip can be expected to
    # beat how similar the patient is to their own average. Leave-one-out avoids
    # each real utterance being compared against a centroid containing itself.
    n_real = len(real)
    loo = []
    for r in real:
        others = (real_centroid * n_real - r["_emb"]) / max(1, n_real - 1)
        loo.append(cosine(r["_emb"], others))

    def stats(values):
        arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
        if arr.size == 0:
            return None
        return {
            "n": int(arr.size),
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
            "median": float(np.median(arr)),
        }

    real_wer = stats([r.get("wer", float("nan")) for r in real])
    syn_wer = stats([r.get("wer", float("nan")) for r in syn])
    real_cer = stats([r.get("cer", float("nan")) for r in real])
    syn_cer = stats([r.get("cer", float("nan")) for r in syn])

    summary = {
        "title": args.title or os.path.basename(args.out_dir.rstrip("/")),
        "asr_model": ASR_MODEL,
        "sv_model": SV_MODEL,
        "real": {"wer": real_wer, "cer": real_cer},
        "synthetic": {"wer": syn_wer, "cer": syn_cer},
        "delta_wer": real_wer["mean"] - syn_wer["mean"] if real_wer and syn_wer else None,
        "delta_cer": real_cer["mean"] - syn_cer["mean"] if real_cer and syn_cer else None,
        "simo": {
            "real_vs_real_centroid_leave_one_out": stats(loo),
            "synthetic_vs_real_centroid": stats([r.get("simo_vs_real_centroid") for r in syn]),
            "synthetic_vs_reference_prompt": stats([r.get("simo_vs_reference") for r in syn])
            if ref_centroid is not None else None,
        },
        "n_reference_prompts": len(ref_embs),
    }

    if pairs:
        paired = []
        by_uid = {r["utt_id"]: r for r in rows}
        for i in range(len(pairs)):
            a, b = by_uid.get(f"r{i}"), by_uid.get(f"s{i}")
            if a and b and "wer" in a and "wer" in b:
                paired.append(a["wer"] - b["wer"])
        summary["paired_delta_wer"] = stats(paired)

    fields = ["group", "utt_id", "audio_path", "transcript", "hypothesis", "wer", "cer",
              "simo_vs_real_centroid", "simo_vs_reference", "error"]
    with open(os.path.join(args.out_dir, "neural_per_utterance.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    json.dump(summary, open(os.path.join(args.out_dir, "neural_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
