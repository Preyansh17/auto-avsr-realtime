#!/usr/bin/env python3
"""USR 2.0 (Haliassos et al., ICLR 2026; github.com/ahaliassos/usr2, MIT) on our patient roles, no training.

Inputs are the existing Auto-AVSR-style 96x96 RGB mouth crops (25 fps) and 16 kHz wav of a split's roles; the video
transform is the one of usr2/demo.py (/255, centre crop 88, grey, normalise 0.421/0.165) and the audio is the raw
waveform cut or padded to frames x 640 samples as in usr2/data/dataset.py. Decoding = usr2 demo: BatchBeamSearch,
decoder (1 - ctc_weight) + CTC prefix (ctc_weight), beam 40, ctc 0.1, no LM, maxlenratio 1.0. Output per role:
<run>/evaluation/<role>.predictions.json (rel_path, ground_truth = raw sentence, prediction, normalised fields and
word edits with the project scorer), and <run>/summary.json.
usage (envs/usr2_v1, GPU): python usr2_eval.py --ckpt X.pth --backbone resnet_transformer_huge --modality v \
         --split-root .../combined_v4 --roles s3_val s3_test s3_oov s3_rainbow --run-dir OUT
"""
import argparse
import json
import types
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

USR2 = Path(os.environ.get("USR2_ROOT", "/scratch/th3482/projects/auto-avsr/third_party/usr2"))
SRC = Path(os.environ.get("DASR_SRC", "/scratch/th3482/projects/auto-avsr/worktree_semg_pat_runs4/Dysarthric_ASR/updated/src"))  # frozen submission worktree (scorer = 10-18 rules)


def remap(p):
    """DATA_REMAP="old_prefix=new_prefix" maps the absolute data paths of the split's role files to another cluster's mirror."""
    m = os.environ.get("DATA_REMAP")
    if not m:
        return p
    old, new = m.split("=", 1)
    return new + p[len(old):] if p.startswith(old) else p


def chunk_mask(T, chunk, left, dev, right=0):
    """(1, T, T) bool mask: frame t attends to frames of its own chunk and `left` previous chunks (-1 = all past)."""
    c = torch.arange(T, device=dev) // chunk
    rel = c.view(-1, 1) - c.view(1, -1)  # query chunk - key chunk
    ok = rel >= -right  # right > 0: also the next `right` chunks (look-ahead latency right x chunk frames)
    if left >= 0:
        ok &= rel <= left
    return ok.unsqueeze(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--backbone", default="resnet_transformer_huge")
    ap.add_argument("--modality", choices=("v", "a", "av"), required=True)
    ap.add_argument("--split-root", type=Path, required=True)
    ap.add_argument("--roles", nargs="+", required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--beam", type=int, default=40)
    ap.add_argument("--time-decode", action="store_true",
                    help="record per-utterance GPU seconds of the encoder and of the attention beam search (cuda-synchronised); "
                         "for two-pass latency: the beam search runs after the sentence ends")
    ap.add_argument("--ctc-weight", type=float, default=0.1)
    ap.add_argument("--decode", choices=("beam", "ctc_greedy"), default="beam",
                    help="ctc_greedy: frame-wise argmax of the modality's CTC head, repeats merged, blanks removed (the only "
                         "decoder usable when streaming; the attention decoder needs the whole utterance)")
    ap.add_argument("--stream-chunk", type=int, default=0,
                    help="> 0: block-wise streaming emulation -- every encoder frame attends only to its own chunk of this many "
                         "frames and --stream-left previous chunks (the frontend's 3D conv still sees 2 future frames = 80 ms)")
    ap.add_argument("--stream-left", type=int, default=-1, help="previous chunks visible (-1 = all past)")
    ap.add_argument("--stream-right", type=int, default=0, help="next chunks visible (look-ahead; 0 = none)")
    ap.add_argument("--nbest-keep", type=int, default=0, help="store up to this many distinct candidates (>= --nbest; 0 = --nbest)")
    ap.add_argument("--nbest", type=int, default=5,
                    help="keep the N best distinct (after normalisation) ended hypotheses per utterance; summary reports sentence "
                         "accuracy @1 and @N (N-best oracle: the reference is among the N candidates)")
    a = ap.parse_args()
    sys.path.insert(0, str(USR2)); sys.path.insert(1, str(SRC))
    import cv2
    import torchaudio
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from torchvision.transforms import CenterCrop, Compose, Grayscale, Lambda
    from data.transforms import NormalizeVideo
    from espnet.asr.asr_utils import parse_hypothesis
    from espnet.nets.batch_beam_search import BatchBeamSearch
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
    from espnet.nets.scorers.length_bonus import LengthBonus
    from utils.utils import UNIGRAM1000_LIST
    from dysarthric_asr.evaluation.metrics import normalize

    OmegaConf.register_new_resolver("len", len, replace=True)
    with initialize_config_dir(config_dir=str(USR2 / "conf"), version_base="1.3"):
        cfg = compose(config_name="config", overrides=[f"model/backbone={a.backbone}"])
    dev = torch.device("cuda")
    model = E2E(len(UNIGRAM1000_LIST), cfg.model.backbone)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    if any(k.startswith("_orig_mod.") for k in ck):
        ck = {k.replace("_orig_mod.", "", 1): v for k, v in ck.items()}
    if any(k.startswith("model.backbone.") for k in ck):
        ck = {k.replace("model.backbone.", "", 1): v for k, v in ck.items() if k.startswith("model.backbone.")}
    rep = model.load_state_dict(ck, strict=True)
    model.eval().to(dev)
    scorers = model.scorers(); scorers["length_bonus"] = LengthBonus(len(UNIGRAM1000_LIST))
    _bs = {}

    def make_bs(beam):
        if beam not in _bs:
            _bs[beam] = BatchBeamSearch(beam_size=beam, vocab_size=len(UNIGRAM1000_LIST),
                                        weights=dict(decoder=1.0 - a.ctc_weight, ctc=a.ctc_weight, length_bonus=0.0), scorers=scorers,
                                        sos=len(UNIGRAM1000_LIST) - 1, eos=len(UNIGRAM1000_LIST) - 1, token_list=UNIGRAM1000_LIST,
                                        pre_beam_score_key=None if a.ctc_weight == 1.0 else "decoder").to(dev)
        return _bs[beam]
    # level 0 = the official decoding; on CUDA OOM the utterance is retried at the next level and the level is recorded
    # (80 GB A100: level 0 always fitted on semg3; 44 GB L40S: long Rainbow passages needed more)
    LADDER = [(a.beam, 1.0), (a.beam, 0.4), (min(a.beam, 20), 0.4), (min(a.beam, 10), 0.4)]
    vt = Compose([Lambda(lambda x: x / 255.0), CenterCrop(88), Lambda(lambda x: x.transpose(0, 1)), Grayscale(),
                  Lambda(lambda x: x.transpose(0, 1)), NormalizeVideo(mean=(0.421,), std=(0.165,)), Lambda(lambda x: x.squeeze(0))])

    def load_video(p):
        cap = cv2.VideoCapture(str(p)); fr = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        cap.release()
        return torch.from_numpy(np.stack(fr)).permute(3, 0, 1, 2).float()  # C,T,H,W

    def edits(r, h):
        from collections import Counter  # noqa: F401
        n, m = len(r), len(h); D = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(n + 1): D[i][0] = i
        for j in range(m + 1): D[0][j] = j
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (r[i - 1] != h[j - 1]))
        i, j, s, d, ins = n, m, 0, 0, 0
        while i or j:
            if i and j and D[i][j] == D[i - 1][j - 1] + (r[i - 1] != h[j - 1]):
                s += r[i - 1] != h[j - 1]; i -= 1; j -= 1
            elif i and D[i][j] == D[i - 1][j] + 1:
                d += 1; i -= 1
            else:
                ins += 1; j -= 1
        return s, d, ins

    a.run_dir.mkdir(parents=True, exist_ok=True); (a.run_dir / "evaluation").mkdir(exist_ok=True)
    summ = {"ckpt": a.ckpt, "backbone": a.backbone, "modality": a.modality, "beam": a.beam, "ctc_weight": a.ctc_weight,
            "decode": a.decode, "stream_chunk": a.stream_chunk, "stream_left": a.stream_left, "stream_right": a.stream_right,
            "missing": rep.missing_keys, "unexpected": rep.unexpected_keys, "roles": {}}
    t0 = time.time()
    for role in a.roles:
        done = a.run_dir / "evaluation" / f"{role}.predictions.json"
        if done.exists():  # restartable: a role whose predictions were written is not decoded again
            out = json.loads(done.read_text())
            e, w = sum(x["edit_distance"] for x in out), sum(x["reference_words"] for x in out)
            summ["roles"][role] = {"edits": e, "words": w, "wer": round(100 * e / max(w, 1), 2)}
            print(role, summ["roles"][role], "(existing predictions)", flush=True)
            continue
        rows = [json.loads(l) for l in (a.split_root / "roles" / f"{role}.jsonl").read_text().splitlines()]
        out = []
        for r in rows:
            vp = remap(r["video_path"])
            if str(vp).endswith(".npz"):  # phone-pipeline crops (devcrop.py): centre 88 of the 96 box, as on the phone
                sys.path.insert(0, str(Path(__file__).resolve().parent)); import s3d_video
                v = s3d_video.eval_tensor(vp)
            else:
                v = vt(load_video(vp))  # T,88,88
            _pad = int(os.environ.get('PAD_FRAMES', '0'))  # endclip: repeat the last frame
            if _pad > 0:
                v = torch.cat([v, v[-1:].repeat(_pad, *([1] * (v.dim() - 1)))], 0)
            T = v.shape[0]
            if a.modality != "v":  # audio only when it is used (a video-only mirror may not carry the wav files)
                wav, sr = torchaudio.load(remap(r["audio_path"])); wav = wav.mean(0)
                assert sr == 16000, sr
                wav = wav[: T * 640] if wav.numel() >= T * 640 else torch.nn.functional.pad(wav, (0, T * 640 - wav.numel()))
            if a.time_decode:
                torch.cuda.synchronize(); te0 = time.perf_counter()
            with torch.no_grad():
                m = chunk_mask(T, a.stream_chunk, a.stream_left, dev, a.stream_right) if a.stream_chunk > 0 else None
                if a.modality == "v":
                    feat = model.encoder(xs_v=v.unsqueeze(0).to(dev), masks=m)
                elif a.modality == "a":
                    feat = model.encoder(xs_a=wav.view(1, -1, 1).to(dev), masks=m)
                else:
                    feat = model.encoder(xs_v=v.unsqueeze(0).to(dev), xs_a=wav.view(1, -1, 1).to(dev), masks=m)
                if a.time_decode:
                    torch.cuda.synchronize(); te1 = time.perf_counter()
                if a.decode == "ctc_greedy":
                    ctc = {"v": model.ctc_v, "a": model.ctc_a, "av": model.ctc_av}[a.modality]
                    ids = ctc.log_softmax(feat).argmax(-1)[0].tolist()
                    toks, prev = [], None
                    for i_ in ids:
                        if i_ != prev and i_ != 0:
                            toks.append(UNIGRAM1000_LIST[i_])
                        prev = i_
                    t = "".join(toks).replace("<eos>", "").replace("▁", " ").strip()
                    hyps, level = [types.SimpleNamespace(asdict=None, text=t, score=0.0)], 0
                for level, (beam, mlr) in enumerate([] if a.decode == "ctc_greedy" else LADDER):
                    try:
                        hyps = make_bs(beam)(x=feat.squeeze(0), modality=a.modality, maxlenratio=mlr, minlenratio=0.0)
                        break
                    except torch.OutOfMemoryError:
                        # official maxlenratio 1.0 allows 25 tokens/s; on unreadable speech or long passages the 40 beams can
                        # exhaust the card (jobs 20272174, 20316965 on 80 GB; BP 28630386 on 44 GB). Retry at the next level.
                        torch.cuda.empty_cache()
                        if level == len(LADDER) - 1:
                            raise
                capped = level > 0
                if a.time_decode:
                    torch.cuda.synchronize(); te2 = time.perf_counter()
            del feat
            torch.cuda.empty_cache()  # long hallucinated beams on unreadable speakers fragmented 80 GB (job 20272174 OOM)
            cands, seen = [], set()
            for h in hyps:  # BatchBeamSearch returns the ended hypotheses sorted by total score, best first
                if a.decode == "ctc_greedy":
                    t = h.text
                else:
                    t, _, _, _ = parse_hypothesis(h.asdict(), UNIGRAM1000_LIST)
                t = t.replace("<eos>", "").replace("▁", " ").strip()
                nt = " ".join(normalize(t).split())
                if nt in seen:
                    continue
                seen.add(nt); cands.append((t, nt, float(h.score)))
                if len(cands) == max(a.nbest, a.nbest_keep):
                    break
            text = cands[0][0]
            ref, hyp = normalize(r["raw_sentence"]).split(), normalize(text).split()
            nref = " ".join(ref)
            s, d, i = edits(ref, hyp)
            out.append(dict(rel_path=r["rel_path"], position=r.get("position"), ground_truth=r["raw_sentence"], prediction=text,
                            normalized_ground_truth=" ".join(ref), normalized_prediction=" ".join(hyp), edit_distance=s + d + i,
                            reference_words=len(ref), substitutions=s, deletions=d, insertions=i, oom_fallback=capped,
                            decode_level=level, decode_setting=("ctc_greedy" if a.decode == "ctc_greedy" else f"beam{LADDER[level][0]}/maxlenratio{LADDER[level][1]}")
                            + (f"/chunk{a.stream_chunk}left{a.stream_left}right{a.stream_right}" if a.stream_chunk > 0 else ""),
                            nbest=[c[0] for c in cands], nbest_scores=[round(c[2], 4) for c in cands],
                            sent_correct_at1=cands[0][1] == nref, sent_correct_atN=any(c[1] == nref for c in cands[:a.nbest]),
                            **({"frames": T, "encoder_s": round(te1 - te0, 4), "decode_s": round(te2 - te1, 4)} if a.time_decode else {})))
        (a.run_dir / "evaluation" / f"{role}.predictions.json").write_text(json.dumps(out, indent=1))
        e, w = sum(x["edit_distance"] for x in out), sum(x["reference_words"] for x in out)
        summ["roles"][role] = {"edits": e, "words": w, "wer": round(100 * e / max(w, 1), 2),
                               "oom_fallback_utts": sum(1 for x in out if x.get("oom_fallback")),
                               "sent_acc@1": round(100 * sum(1 for x in out if x.get("sent_correct_at1")) / len(out), 2),
                               f"sent_acc@{a.nbest}": round(100 * sum(1 for x in out if x.get("sent_correct_atN")) / len(out), 2)}
        print(role, summ["roles"][role], f"{time.time() - t0:.0f}s", flush=True)
    (a.run_dir / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")


if __name__ == "__main__":
    main()
