"""Speaker-similarity and intelligibility metrics for real vs synthetic patient speech (v2).

Reproduces the objective assessment of Anuprabha et al., Interspeech 2025 ("Fairness in
Dysarthric Speech Synthesis"), adapted from F5-TTS to Higgs Audio v2, with these changes
over v1:

  * Real clips that Higgs was conditioned on (the reference clip, or the clips stitched into
    it) are excluded from the real pool. v1 left them in, so synthetic clips were partly
    compared against the very audio they were cloned from.
  * Two independent speaker-verification models, WavLM-base-plus-sv and NVIDIA TitaNet-large.
    A voice-match claim that both agree on is worth more than one from a single model, and
    v1's model disagreed with a human listener on two short clips.
  * "Reference typicality": how similar the reference clip is to the patient's other real
    clips, compared with how similar those clips are to each other. A low value means the
    reference is an odd sample of the patient, whatever the model does with it.
  * Deletions and insertions are counted separately (jiwer), which is the signature that
    tells "the ASR misses words" (real dysarthria) from "the ASR invents words" (generator
    artefacts).
  * Per-speaker output, and sharding (--shard/--num-shards, then --merge) so a large run
    can be chained as a Slurm array across GPUs.

Embeddings and transcripts are computed per shard and written to disk; every statistic that
needs the whole pool (centroids, leave-one-out ceilings) is computed at merge time.

    python neural_metrics_v2.py --real-manifest R/manifests/real_manifest.csv \
        --synth-metadata 'R/synthetic/metadata/*.csv' --references-csv R/manifests/references.csv \
        --out-dir out/run --shard 0 --num-shards 8
    python neural_metrics_v2.py ...same args... --out-dir out/run --merge
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import re
import sys
import unicodedata

import numpy as np

from prosody_metrics_v2 import load_items

SR = 16000
ASR_MODEL = "facebook/hubert-large-ls960-ft"
WAVLM_MODEL = "microsoft/wavlm-base-plus-sv"
TITANET_MODEL = "nvidia/speakerverification_en_titanet_large"
MAX_SEC = 30.0
SV_MODELS = ("wavlm", "titanet")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).upper()
    text = re.sub(r"[^A-Z' ]+", " ", text)
    return " ".join(text.split())


def _load(path: str) -> np.ndarray:
    import librosa

    wav, _ = librosa.load(path, sr=SR, mono=True)
    return wav[: int(MAX_SEC * SR)].astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


class Scorer:
    def __init__(self, device: str):
        import torch
        from nemo.collections.asr.models import EncDecSpeakerLabelModel
        from transformers import AutoFeatureExtractor, HubertForCTC, Wav2Vec2Processor, WavLMForXVector

        self.torch, self.device = torch, device
        self.asr_proc = Wav2Vec2Processor.from_pretrained(ASR_MODEL)
        self.asr = HubertForCTC.from_pretrained(ASR_MODEL).to(device).eval()
        self.wavlm_fe = AutoFeatureExtractor.from_pretrained(WAVLM_MODEL)
        self.wavlm = WavLMForXVector.from_pretrained(WAVLM_MODEL).to(device).eval()
        self.titanet = EncDecSpeakerLabelModel.from_pretrained(TITANET_MODEL).to(device).eval()

    def transcribe(self, wav: np.ndarray) -> str:
        torch = self.torch
        with torch.inference_mode():
            inputs = self.asr_proc(wav, sampling_rate=SR, return_tensors="pt").to(self.device)
            ids = torch.argmax(self.asr(**inputs).logits, dim=-1)
        return self.asr_proc.batch_decode(ids)[0]

    def embed(self, wav: np.ndarray) -> dict[str, np.ndarray]:
        torch = self.torch
        with torch.inference_mode():
            inputs = self.wavlm_fe(wav, sampling_rate=SR, return_tensors="pt").to(self.device)
            e1 = torch.nn.functional.normalize(self.wavlm(**inputs).embeddings, dim=-1)
            sig = torch.from_numpy(wav)[None].to(self.device)
            _, e2 = self.titanet.forward(input_signal=sig, input_signal_length=torch.tensor([sig.shape[1]]).to(self.device))
            e2 = torch.nn.functional.normalize(e2, dim=-1)
        return {"wavlm": e1.squeeze(0).float().cpu().numpy(), "titanet": e2.squeeze(0).float().cpu().numpy()}


CSV_FIELDS = ["group", "utt_id", "audio_path", "transcript", "speaker", "severity", "session",
              "hypothesis", "wer", "cer", "n_ref", "n_sub", "n_del", "n_ins", "error"]


def score_shard(scorer: Scorer, items: list[dict]) -> tuple[list[dict], dict[str, np.ndarray]]:
    import jiwer

    dims = {"wavlm": 512, "titanet": 192}
    embs = {m: np.full((len(items), d), np.nan, dtype=np.float32) for m, d in dims.items()}
    rows = []
    for i, it in enumerate(items):
        row = {k: it.get(k, "") for k in CSV_FIELDS if k not in ("hypothesis", "wer", "cer", "n_ref", "n_sub", "n_del", "n_ins", "error")}
        try:
            wav = _load(it["audio_path"])
            e = scorer.embed(wav)
            for m in SV_MODELS:
                embs[m][i] = e[m]
            if it["group"] != "reference":
                ref = normalize(it["transcript"])
                hyp = normalize(scorer.transcribe(wav))
                row["hypothesis"] = hyp
                if ref:
                    out = jiwer.process_words(ref, hyp if hyp else "<empty>")
                    n_ref = len(ref.split())
                    row.update(wer=float(jiwer.wer(ref, hyp)) if hyp else 1.0,
                               cer=float(jiwer.cer(ref, hyp)) if hyp else 1.0,
                               n_ref=n_ref, n_sub=out.substitutions,
                               n_del=out.deletions if hyp else n_ref,
                               n_ins=out.insertions if hyp else 0)
            row["error"] = ""
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
        if (i + 1) % 50 == 0:
            print(f"  scored {i + 1}/{len(items)}", flush=True)
    return rows, embs


# --------------------------------------------------------------------------- #
# merge / statistics
# --------------------------------------------------------------------------- #
def _excluded_real_paths(references_csv: str | None) -> set[str]:
    """Audio the synthetic clips were cloned from: the reference itself and, for stitched
    references, every clip that was stitched into it."""
    out: set[str] = set()
    if not references_csv:
        return out
    for row in csv.DictReader(open(references_csv)):
        out.add(row.get("audio_path", ""))
        for p in (row.get("stitched_source_audio_paths") or "").split("|"):
            if p:
                out.add(p)
    return out


def _stats(values) -> dict | None:
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return None
    return {"n": int(arr.size), "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0, "median": float(np.median(arr))}


def _unit(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-10)


def speaker_block(rows: list[dict], embs: dict[str, np.ndarray], excluded: set[str]) -> dict:
    idx = {(r["group"], r["audio_path"]): i for i, r in enumerate(rows)}
    real = [i for i, r in enumerate(rows) if r["group"] == "real" and not r["error"]]
    syn = [i for i, r in enumerate(rows) if r["group"] == "synthetic" and not r["error"]]
    ref = [i for i, r in enumerate(rows) if r["group"] == "reference" and not r["error"]]
    pool = [i for i in real if rows[i]["audio_path"] not in excluded]

    def rate(sel, key):
        tot = sum(int(rows[i][key] or 0) for i in sel if rows[i].get("n_ref") not in ("", None))
        n = sum(int(rows[i]["n_ref"]) for i in sel if rows[i].get("n_ref") not in ("", None))
        return tot / n if n else None

    def wer_stats(sel, key):
        return _stats([float(rows[i][key]) for i in sel if rows[i].get(key) not in ("", None)])

    out: dict = {
        "n_real": len(real), "n_real_pool_after_exclusion": len(pool), "n_synthetic": len(syn),
        "n_excluded_reference_sources": len(real) - len(pool),
        "real": {"wer": wer_stats(real, "wer"), "cer": wer_stats(real, "cer"),
                 "sub_rate": rate(real, "n_sub"), "del_rate": rate(real, "n_del"), "ins_rate": rate(real, "n_ins")},
        "synthetic": {"wer": wer_stats(syn, "wer"), "cer": wer_stats(syn, "cer"),
                      "sub_rate": rate(syn, "n_sub"), "del_rate": rate(syn, "n_del"), "ins_rate": rate(syn, "n_ins")},
        "simo": {},
    }
    rw, sw = out["real"]["wer"], out["synthetic"]["wer"]
    out["delta_wer"] = rw["mean"] - sw["mean"] if rw and sw else None

    for m in SV_MODELS:
        E = _unit(embs[m])
        res: dict = {}
        if len(pool) >= 3:
            P = E[pool]
            centroid = P.mean(axis=0)
            loo = []
            for k in range(len(pool)):
                others = (centroid * len(pool) - P[k]) / (len(pool) - 1)
                loo.append(cosine(P[k], others))
            res["real_ceiling_leave_one_out"] = _stats(loo)
            res["synthetic_vs_real_centroid"] = _stats([cosine(E[i], centroid) for i in syn])
            if ref:
                R = E[ref[0]]
                res["synthetic_vs_reference"] = _stats([cosine(E[i], R) for i in syn])
                # Is the reference a typical sample of this patient? Compare its similarity to
                # the real clips with how similar those clips are to each other.
                res["reference_vs_real_pool"] = _stats([cosine(R, P[k]) for k in range(len(pool))])
        out["simo"][m] = res
    return out


def merge(args, items: list[dict], pairs: list[dict]) -> None:
    rows, embs = [], {m: [] for m in SV_MODELS}
    files = sorted(glob.glob(os.path.join(args.out_dir, "neural.shard*.csv")))
    if not files:
        sys.exit(f"no shard files in {args.out_dir}")
    if args.num_shards > 1 and len(files) != args.num_shards:
        sys.exit(f"expected {args.num_shards} shard files in {args.out_dir}, found {len(files)}")
    for f in files:
        rows += list(csv.DictReader(open(f)))
        z = np.load(f.replace(".csv", ".npz"))
        for m in SV_MODELS:
            embs[m].append(z[m])
    embs = {m: np.concatenate(v) for m, v in embs.items()}
    print(f"merged {len(rows)} rows from {len(files)} shards", flush=True)
    if len(rows) < len(items):
        print(f"WARNING: expected {len(items)} rows, got {len(rows)}; some shards may be missing", flush=True)

    # Clips the prosody merge dropped as too short (near-empty audio) are dropped here too, so
    # both reports describe the same clips. Run the prosody merge first.
    short_file = os.path.join(args.out_dir, "excluded_short_clips.csv")
    if os.path.exists(short_file):
        short = {r["audio_path"] for r in csv.DictReader(open(short_file))}
        for r in rows:
            if r["audio_path"] in short and r["group"] in ("real", "synthetic"):
                r["error"] = "excluded: clip shorter than 0.3 s"
        print(f"excluded {sum(1 for r in rows if r['error'].startswith('excluded'))} short clips", flush=True)
    else:
        print("WARNING: no excluded_short_clips.csv; run the prosody merge first", flush=True)

    with open(os.path.join(args.out_dir, "neural_per_utterance.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    excluded = _excluded_real_paths(args.references_csv)
    speakers = sorted({r["speaker"] for r in rows if r["speaker"]})
    summary = {"title": args.title or os.path.basename(args.out_dir.rstrip("/")),
               "asr_model": ASR_MODEL, "sv_models": {"wavlm": WAVLM_MODEL, "titanet": TITANET_MODEL},
               "overall": speaker_block(rows, embs, excluded), "per_speaker": {}}
    if len(speakers) >= 2:
        for s in speakers:
            sel = [i for i, r in enumerate(rows) if r["speaker"] == s]
            summary["per_speaker"][s] = speaker_block([rows[i] for i in sel], {m: embs[m][sel] for m in SV_MODELS}, excluded)
            sev = next((rows[i]["severity"] for i in sel if rows[i].get("severity")), "")
            summary["per_speaker"][s]["severity"] = sev

    if pairs:
        by = {(r["group"], r["audio_path"]): r for r in rows}
        d = []
        for p in pairs:
            a, b = by.get(("real", p["real_path"])), by.get(("synthetic", p["syn_path"]))
            if a and b and a.get("wer") not in ("", None) and b.get("wer") not in ("", None):
                d.append(float(a["wer"]) - float(b["wer"]))
        summary["paired_delta_wer"] = _stats(d)

    json.dump(summary, open(os.path.join(args.out_dir, "neural_summary.json"), "w"), indent=2)
    md = render(summary)
    open(os.path.join(args.out_dir, "neural_summary.md"), "w").write(md)
    print(md)


def _m(x, key="mean", digits=3):
    return "-" if not x else f"{x[key]:.{digits}f}"


def _row(name: str, sev: str, b: dict) -> str:
    r, s = b["real"], b["synthetic"]
    cells = [name, sev, f"{b['n_real']}/{b['n_synthetic']}", _m(r["wer"]), _m(s["wer"]),
             "-" if b["delta_wer"] is None else f"{b['delta_wer']:+.3f}",
             f"{r['del_rate']:.2f}/{r['ins_rate']:.2f}" if r["del_rate"] is not None else "-",
             f"{s['del_rate']:.2f}/{s['ins_rate']:.2f}" if s["del_rate"] is not None else "-"]
    for m in SV_MODELS:
        v = b["simo"][m]
        cells += [_m(v.get("real_ceiling_leave_one_out")), _m(v.get("synthetic_vs_real_centroid")),
                  _m(v.get("reference_vs_real_pool"))]
    return "| " + " | ".join(cells) + " |"


def render(summary: dict) -> str:
    md = [f"# Neural similarity: {summary['title']}", ""]
    md.append("WER uses HuBERT-large, which is close to saturated on this speech, so treat ΔWER as weak; "
              "del/ins are the deletion and insertion rates per reference word (real dysarthria tends to "
              "*delete*, generator artefacts *insert*). Voice match is cosine similarity of speaker "
              "embeddings against the centroid of the patient's real clips, **excluding the clips Higgs "
              "was conditioned on**. `ceiling` is real-vs-real leave-one-out: nothing synthetic can be "
              "expected to beat it. `ref→real` is how similar the reference clip is to the patient's "
              "real clips; if it is well below the ceiling the reference is an atypical sample.")
    md.append("")
    head = ["Speaker", "Severity", "n real/syn", "WER real", "WER syn", "ΔWER", "del/ins real", "del/ins syn"]
    for m in SV_MODELS:
        head += [f"{m} ceiling", f"{m} syn", f"{m} ref→real"]
    md.append("| " + " | ".join(head) + " |")
    md.append("|" + "---|" * len(head))
    md.append(_row("ALL", "", summary["overall"]))
    for s, b in summary["per_speaker"].items():
        md.append(_row(s, b.get("severity", ""), b))
    ex = summary["overall"]["n_excluded_reference_sources"]
    md += ["", f"Real clips excluded from the pool because they were reference sources: {ex}."]
    if summary.get("paired_delta_wer"):
        p = summary["paired_delta_wer"]
        md.append(f"Paired ΔWER (same sentence, real minus synthetic): mean {p['mean']:+.3f}, n={p['n']}.")
    return "\n".join(md) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs")
    ap.add_argument("--real-manifest")
    ap.add_argument("--synth-metadata")
    ap.add_argument("--references-csv")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--title", default="")
    args = ap.parse_args()
    if not args.pairs and not (args.real_manifest and args.synth_metadata):
        ap.error("provide --pairs, or both --real-manifest and --synth-metadata")

    os.makedirs(args.out_dir, exist_ok=True)
    items, pairs = load_items(args)
    if args.merge:
        merge(args, items, pairs)
        return

    if args.limit:
        seen: dict[str, int] = {}
        capped = []
        for it in items:
            if seen.get(it["group"], 0) < args.limit:
                capped.append(it)
                seen[it["group"]] = seen.get(it["group"], 0) + 1
        items = capped
    order = sorted(range(len(items)), key=lambda i: hashlib.md5(items[i]["audio_path"].encode()).hexdigest())
    mine = [items[i] for i in order[args.shard :: args.num_shards]]

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"shard {args.shard}/{args.num_shards}: {len(mine)} of {len(items)} clips on {device}", flush=True)
    scorer = Scorer(device)
    rows, embs = score_shard(scorer, mine)
    stem = os.path.join(args.out_dir, f"neural.shard{args.shard:03d}of{args.num_shards:03d}")
    with open(stem + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    np.savez(stem + ".npz", **embs)
    print(f"wrote {stem}.csv/.npz: {len(rows)} rows, {sum(1 for r in rows if r['error'])} errors", flush=True)
    if args.num_shards == 1:
        merge(args, items, pairs)


if __name__ == "__main__":
    sys.exit(main())
