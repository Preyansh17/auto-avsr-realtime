#!/usr/bin/env python3
"""Fine-tune USR 2.0 (github.com/ahaliassos/usr2, MIT; its repository has inference code only) on one patient's training role.

Modes
  check-seg  The released unigram1000 SentencePiece model is not published (only utils/labels/unigram1000_units.txt), so the
             training targets need our own segmentation of each word "▁WORD" into units. Two candidates: "minpiece" (Viterbi,
             fewest units, ties -> longer first unit) and "longest" (greedy longest match). For each utterance of --roles, the
             released model's teacher-forced attention-decoder log-probability of both unit sequences is computed; the model's own
             preference tells which segmentation is closer to the one it was trained with. Writes <run>/check_seg.json.
  train      Full fine-tuning: loss = 0.1 * CTC(video head, summed, / target length) + 0.9 * label-smoothed (0.1) CE of the attention
             decoder (video output layer), teacher forcing with <sos>/<eos> = last unit. AdamW lr --lr, weight decay 0.01, linear
             warmup --warmup then linear decay to 0 at --updates; one utterance per forward, --accum forwards per update; bf16
             autocast. Every --eval-every updates: val WER (beam --val-beam, CTC weight 0.1); the best (ties -> lower val loss) model
             is kept as <run>/best.pth (state dict). Seeded (python, numpy, torch, data order).
             --ctc-weight w changes the loss to w * CTC + (1 - w) * CE; --stream-chunk N (--stream-left L) trains and validates with
             block-wise encoder attention masks (frame t sees its chunk of N frames and L previous chunks), i.e. streaming-aware
             fine-tuning; --val-decode ctc_greedy chooses the checkpoint by CTC-greedy val WER (the streaming decoder).
             --modality av: audio-visual fine-tuning; each utterance also loads its 16 kHz wav (row "audio_path", mono, cut or
             padded to frames x 640 samples as in usr2_eval.py), the encoder gets xs_v and xs_a, and the losses use the audio-visual
             CTC head (ctc_av) and decoder output layer (out_layer_av); validation decodes with modality "av". Use av roles (e.g.
             s3cd_train / s3cd_val: semg3 click-duck v4 audio + the same mouth video).
             --video-aug: training videos get the Auto-AVSR augmentation (random 88 crop, time masking), see video_loader.
  wise       theta = (1 - a) * released + a * fine-tuned for each --alpha -> <run>/wise_a<a>.pth (evaluated with usr2_eval.py);
             with several --ft the fine-tuned weights are first averaged uniformly (model soup, Wortsman et al. 2022).
usage (envs/usr2_v1, GPU): python usr2_ft.py MODE --ckpt RELEASED.pth --split-root SPLIT --run-dir OUT [...]
"""
import argparse
import hashlib
import json
import os
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

USR2 = Path(os.environ.get("USR2_ROOT", "/scratch/th3482/projects/auto-avsr/third_party/usr2"))
SRC = Path(os.environ.get("DASR_SRC", "/scratch/th3482/projects/auto-avsr/worktree_semg_pat_runs4/Dysarthric_ASR/updated/src"))  # frozen scorer (10-18 rules)


def _read_wav16(path):  # stdlib reader: env torchaudio has no audio backend
    import wave, numpy as _np
    with wave.open(str(path)) as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        assert sw == 2, (path, sw)
        x = _np.frombuffer(w.readframes(n), dtype=_np.int16).astype(_np.float32) / 32768.0
    return torch.from_numpy(x.reshape(-1, ch).T.copy()), sr


def remap(p):
    """DATA_REMAP="old_prefix=new_prefix" maps the absolute data paths of the split's role files to another cluster's mirror."""
    m = os.environ.get("DATA_REMAP")
    if not m:
        return p
    old, new = m.split("=", 1)
    return new + p[len(old):] if p.startswith(old) else p


def build(a, dev):
    sys.path.insert(0, str(USR2)); sys.path.insert(1, str(SRC))
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
    from utils.utils import UNIGRAM1000_LIST
    OmegaConf.register_new_resolver("len", len, replace=True)
    with initialize_config_dir(config_dir=str(USR2 / "conf"), version_base="1.3"):
        cfg = compose(config_name="config", overrides=[f"model/backbone={a.backbone}"])
    model = E2E(len(UNIGRAM1000_LIST), cfg.model.backbone)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    if any(k.startswith("_orig_mod.") for k in ck):
        ck = {k.replace("_orig_mod.", "", 1): v for k, v in ck.items()}
    if any(k.startswith("model.backbone.") for k in ck):
        ck = {k.replace("model.backbone.", "", 1): v for k, v in ck.items() if k.startswith("model.backbone.")}
    rep = model.load_state_dict(ck, strict=True)
    assert not rep.missing_keys and not rep.unexpected_keys
    return model.to(dev), UNIGRAM1000_LIST


class Seg:
    def __init__(self, units):
        self.id = {u: i for i, u in enumerate(units) if i not in (0, len(units) - 1)}  # skip <blank>, <eos>
        self.maxlen = max(len(u) for u in self.id)

    def word(self, w, mode):
        s = "▁" + w
        if mode == "longest":
            out, i = [], 0
            while i < len(s):
                for L in range(min(self.maxlen, len(s) - i), 0, -1):
                    if s[i:i + L] in self.id and (i > 0 or s[i:i + L].startswith("▁")):
                        out.append(s[i:i + L]); i += L; break
                else:
                    return None
            return out
        best = [(0, 0, None)] + [(math.inf, 0, None)] * len(s)  # (pieces, -first piece length, back pointer)
        for j in range(1, len(s) + 1):
            for i in range(max(0, j - self.maxlen), j):
                p = s[i:j]
                if p not in self.id or (i == 0 and not p.startswith("▁")) or best[i][0] == math.inf:
                    continue
                cand = (best[i][0] + 1, best[i][1] if i else -(j - i), i)
                if cand[:2] < best[j][:2]:
                    best[j] = cand
        if best[-1][0] == math.inf:
            return None
        out, j = [], len(s)
        while j:
            i = best[j][2]; out.append(s[i:j]); j = i
        return out[::-1]

    def __call__(self, text, mode):
        ids = []
        for w in text.upper().split():
            ps = self.word(w, mode)
            if ps is None:
                return None
            ids += [self.id[p] for p in ps]
        return ids


def text_of(r):
    sys.path.insert(1, str(SRC))
    from dysarthric_asr.evaluation.metrics import normalize
    return normalize(r.get("raw_sentence") or r["transcript"])  # old recordings carry "transcript" only


def video_loader(aug_rng=None, time_mask=True, cfg=None):
    """aug_rng None: eval transform (/255, centre crop 88, grey, normalise). aug_rng = random.Random: the Auto-AVSR training
    transform in its order (/255, random crop 88, grey, AdaptiveTimeMask(window 10, stride 25) = for every started 25 frames one
    span of 0..9 frames set to 0 (black) at a random start, normalise), drawn from aug_rng (own seeded stream)."""
    from torchvision.transforms import CenterCrop, Compose, Grayscale, Lambda
    from data.transforms import NormalizeVideo
    vt = Compose([Lambda(lambda x: x / 255.0), CenterCrop(88), Lambda(lambda x: x.transpose(0, 1)), Grayscale(),
                  Lambda(lambda x: x.transpose(0, 1)), NormalizeVideo(mean=(0.421,), std=(0.165,)), Lambda(lambda x: x.squeeze(0))])
    grey, norm = Grayscale(), NormalizeVideo(mean=(0.421,), std=(0.165,))

    def train_t(x):  # x: C,T,H,W in 0..255
        C, T, H, W = x.shape
        y0, x0 = aug_rng.randint(0, H - 88), aug_rng.randint(0, W - 88)
        x = grey((x[:, :, y0:y0 + 88, x0:x0 + 88] / 255.0).transpose(0, 1)).transpose(0, 1)  # 1,T,88,88
        for _ in range(int((T + 25 - 0.1) // 25) if time_mask else 0):
            t = aug_rng.randrange(0, 10)
            if T - t <= 0 or t == 0:
                continue
            s0 = aug_rng.randrange(0, T - t)
            x[:, s0:s0 + t] = 0
        return norm(x).squeeze(0)

    def load(p):
        if str(p).endswith(".npz"):  # phone-pipeline crops (devcrop.py) and the delivery augmentations (s3d_video.py)
            import s3d_video
            return s3d_video.eval_tensor(p) if aug_rng is None else s3d_video.train_tensor(p, aug_rng, cfg)
        assert cfg is None or cfg.trivial(), "the delivery augmentations need devcrop .npz inputs"
        import cv2  # only for mp4 crops (cv2 needs libGL, absent on login nodes)
        cap = cv2.VideoCapture(str(p)); fr = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        cap.release()
        x = torch.from_numpy(np.stack(fr)).permute(3, 0, 1, 2).float()
        return vt(x) if aug_rng is None else train_t(x)  # T,88,88
    return load


def rows(a, role):
    return [json.loads(l) for l in (a.split_root / "roles" / f"{role}.jsonl").read_text().splitlines()]


def chunk_mask(T, chunk, left, dev, right=0):
    """(1, T, T) bool mask: frame t attends to frames of its own chunk and `left` previous chunks (-1 = all past)."""
    c = torch.arange(T, device=dev) // chunk
    rel = c.view(-1, 1) - c.view(1, -1)
    ok = rel >= -right  # right > 0: also the next `right` chunks (look-ahead latency right x chunk frames)
    if left >= 0:
        ok &= rel <= left
    return ok.unsqueeze(0)


def stream_mask(a, T, dev):
    return chunk_mask(T, a.stream_chunk, a.stream_left, dev, getattr(a, "stream_right", 0)) if getattr(a, "stream_chunk", 0) > 0 else None


def load_wav(path, T):
    wav, sr = _read_wav16(str(path)); wav = wav.mean(0)
    assert sr == 16000, (path, sr)
    return wav[: T * 640] if wav.numel() >= T * 640 else F.pad(wav, (0, T * 640 - wav.numel()))


def load_wav_full(path):  # V1: whole 16 kHz clip, padded to a multiple of 640 samples (one 25 fps frame)
    wav, sr = _read_wav16(str(path)); wav = wav.mean(0)
    assert sr == 16000, (path, sr)
    return F.pad(wav, (0, (-wav.numel()) % 640))


def forward_losses(model, v, ids, eos, dev, ls=0.1, a=None, wav=None):
    from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask
    m = stream_mask(a, v.shape[0], dev) if (a is not None and v is not None) else None
    if v is None:  # V1: audio-only row (TTS of new sentences) through the shared encoder's audio input
        feat = model.encoder(xs_a=wav.view(1, -1, 1).to(dev))
        ctc_head, out_layer = model.ctc_a, model.decoder.out_layer_a
    elif wav is None:
        feat = model.encoder(xs_v=v.unsqueeze(0).to(dev), masks=m)
        ctc_head, out_layer = model.ctc_v, model.decoder.out_layer_v
    else:  # audio-visual: video + raw waveform, audio-visual CTC head and decoder output layer
        feat = model.encoder(xs_v=v.unsqueeze(0).to(dev), xs_a=wav.view(1, -1, 1).to(dev), masks=m)
        ctc_head, out_layer = model.ctc_av, model.decoder.out_layer_av
    lp = ctc_head.log_softmax(feat)  # 1,T,V
    tgt = torch.tensor(ids, device=dev)
    ctc = F.ctc_loss(lp.transpose(0, 1).float(), tgt.unsqueeze(0), [lp.shape[1]], [len(ids)], blank=0, reduction="sum",
                     zero_infinity=True) / len(ids)
    ys_in = torch.tensor([eos] + ids, device=dev).unsqueeze(0)
    ys_out = torch.tensor(ids + [eos], device=dev)
    x, _ = model.decoder(ys_in, subsequent_mask(ys_in.shape[1], device=dev).unsqueeze(0), feat, None)
    logits = out_layer(x).squeeze(0).float()
    ce = F.cross_entropy(logits, ys_out, label_smoothing=ls)
    nll = F.cross_entropy(logits, ys_out, reduction="sum")
    return ctc, ce, nll


def check_seg(a):
    dev = torch.device("cuda")
    model, units = build(a, dev)
    model.eval()
    seg, load, eos = Seg(units), video_loader(), len(units) - 1
    out = {"per_role": {}}
    with torch.no_grad():
        for role in a.roles:
            res = {"n": 0, "same": 0, "lp_minpiece": 0.0, "lp_longest": 0.0, "minpiece_wins": 0, "longest_wins": 0, "unsegmentable": 0}
            for r in rows(a, role):
                t = text_of(r)
                m, g = seg(t, "minpiece"), seg(t, "longest")
                if m is None or g is None:
                    res["unsegmentable"] += 1; continue
                v = load(remap(r["video_path"]))
                res["n"] += 1
                if m == g:
                    res["same"] += 1; continue
                _, _, nm = forward_losses(model, v, m, eos, dev)
                _, _, ng = forward_losses(model, v, g, eos, dev)
                res["lp_minpiece"] -= float(nm); res["lp_longest"] -= float(ng)
                res["minpiece_wins" if nm < ng else "longest_wins"] += 1
            out["per_role"][role] = res
            print(role, res, flush=True)
    (a.run_dir / "check_seg.json").write_text(json.dumps(out, indent=1) + "\n")


def ctc_greedy_text(model, feat, units, modality="v"):
    ids = {"v": model.ctc_v, "av": model.ctc_av}[modality].log_softmax(feat).argmax(-1)[0].tolist()
    toks, prev = [], None
    for i_ in ids:
        if i_ != prev and i_ != 0:
            toks.append(units[i_])
        prev = i_
    return "".join(toks)


def decode_wer(model, units, load, rs, beam, dev, a=None):
    from espnet.asr.asr_utils import parse_hypothesis
    from espnet.nets.batch_beam_search import BatchBeamSearch
    from espnet.nets.scorers.length_bonus import LengthBonus
    sys.path.insert(1, str(SRC))
    from dysarthric_asr.evaluation.metrics import normalize
    sc = model.scorers(); sc["length_bonus"] = LengthBonus(len(units))
    bs = BatchBeamSearch(beam_size=beam, vocab_size=len(units), weights=dict(decoder=0.9, ctc=0.1, length_bonus=0.0), scorers=sc,
                         sos=len(units) - 1, eos=len(units) - 1, token_list=units, pre_beam_score_key="decoder").to(dev)
    e = w = 0
    for r in rs:
        v = load(remap(r["video_path"]))
        mod = getattr(a, "modality", "v") if a is not None else "v"
        with torch.no_grad():
            m = stream_mask(a, v.shape[0], dev) if a is not None else None
            if mod == "av":
                feat = model.encoder(xs_v=v.unsqueeze(0).to(dev), xs_a=load_wav(remap(r["audio_path"]), v.shape[0]).view(1, -1, 1).to(dev), masks=m)
            else:
                feat = model.encoder(xs_v=v.unsqueeze(0).to(dev), masks=m)
            if a is not None and a.val_decode == "ctc_greedy":
                text = ctc_greedy_text(model, feat, units, mod)
            else:
                hyp = bs(x=feat.squeeze(0), modality=mod, maxlenratio=1.0, minlenratio=0.0)
                text, _, _, _ = parse_hypothesis(hyp[0].asdict(), units)
        ref, h = normalize(r["raw_sentence"]).split(), normalize(text.replace("<eos>", "").replace("▁", " ")).split()
        D = list(range(len(h) + 1))
        for i in range(1, len(ref) + 1):
            prev, D[0] = D[0], i
            for j in range(1, len(h) + 1):
                prev, D[j] = D[j], min(D[j] + 1, D[j - 1] + 1, prev + (ref[i - 1] != h[j - 1]))
        e += D[-1]; w += len(ref)
    return 100.0 * e / max(w, 1)



class LoRALinear(torch.nn.Module):
    """y = W x + (alpha / r) * B A x; W frozen. merged() gives the plain weight, so saved checkpoints keep the original keys."""

    def __init__(self, base, r, alpha):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = torch.nn.Parameter(torch.randn(r, base.in_features) * (1.0 / r))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        return self.base(x) + (x @ self.A.t() @ self.B.t()) * self.scale

    def merged(self):
        return self.base.weight + (self.B @ self.A) * self.scale


LORA_TARGETS = ("linear_q", "linear_k", "linear_v", "linear_out", "w_1", "w_2")


def add_lora(model, r, alpha):
    """LoRA on every attention projection and feed-forward layer of the encoder and decoder; everything else frozen."""
    for p_ in model.parameters():
        p_.requires_grad_(False)
    n = 0
    for name, mod in list(model.named_modules()):
        for t in LORA_TARGETS:
            child = getattr(mod, t, None)
            if isinstance(child, torch.nn.Linear):
                setattr(mod, t, LoRALinear(child, r, alpha)); n += 1
    return n


def plain_state(model):
    """state_dict with LoRA merged and the original key names (".base." removed, A / B dropped)."""
    sd = {}
    for k, v in model.state_dict().items():
        if k.endswith(".A") or k.endswith(".B"):
            continue
        sd[k.replace(".base.", ".")] = v
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            sd[f"{name}.weight"] = mod.merged().detach().clone()
    return sd


def train(a):
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    dev = torch.device("cuda")
    model, units = build(a, dev)
    seg, load, eos = Seg(units), video_loader(), len(units) - 1
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import s3d_video
    cfg = s3d_video.AugCfg(speed=tuple(map(float, a.aug_speed.split(","))) if a.aug_speed else None, trunc=a.aug_trunc,
                           trunc_p=a.aug_trunc_p, affine=tuple(map(float, a.aug_affine.split(","))) if a.aug_affine else None,
                           photo=a.aug_photo, p=a.aug_p, time_mask=not a.no_time_mask, photo_wide=a.aug_photo_wide)
    assert not a.aug_photo_wide or a.aug_photo, "--aug-photo-wide needs --aug-photo"
    aug_rng = random.Random(a.seed + 2000) if a.video_aug else None
    if not a.video_aug:
        assert cfg.trivial(), "--aug-* need --video-aug"
    load_tr = video_loader(aug_rng, time_mask=not a.no_time_mask, cfg=cfg) if a.video_aug else load
    tr = []
    train_rows = rows(a, a.train_role)
    if a.train_n:  # random subset of the training sentences (seed = run seed; nested across N for one seed)
        idx = list(range(len(train_rows))); random.Random(a.seed).shuffle(idx)
        train_rows = [train_rows[i] for i in sorted(idx[: a.train_n])]
    for role in a.extra_train_roles:  # other speakers' recordings appended to the patient's own training sentences
        role, _, rep_ = role.partition("*")  # "role*k" = k copies (oversampling)
        extra = rows(a, role) * int(rep_ or 1)
        print(f"extra train role {role} x{rep_ or 1}: {len(extra)} rows", flush=True)
        train_rows = train_rows + extra
    for f in a.extra_train_jsonl:  # extra training rows from a manifest outside the split (e.g. generated lip videos of new sentences)
        extra = [json.loads(l) for l in Path(f).read_text().splitlines() if l.strip()]
        print(f"extra train jsonl {f}: {len(extra)} rows", flush=True)
        train_rows = train_rows + extra
    for r in train_rows:
        ids = seg(text_of(r), a.seg)
        if ids and r.get("audio_only"):
            tr.append((None, ids, r["audio_path"]))
        elif ids:
            tr.append((remap(r["video_path"]), ids, remap(r["audio_path"]) if a.modality == "av" else None))
    ts = []  # PLAN 7.22 D synthetic pool
    if a.syn_jsonl:
        for r in (json.loads(l) for l in Path(a.syn_jsonl).read_text().splitlines() if l.strip()):
            ids_ = seg(text_of(r), a.seg)
            if ids_: ts.append((remap(r["video_path"]), ids_, None))
        print(f"synthetic pool {a.syn_jsonl}: {len(ts)} rows, share {a.syn_share}, start {a.syn_start}, ramp {a.syn_ramp}, dbn {a.dbn}", flush=True)
    bns = [m_ for m_ in model.modules() if isinstance(m_, torch.nn.modules.batchnorm._BatchNorm)]
    if a.dbn: print(f"dbn: {len(bns)} BatchNorm modules", flush=True); assert bns, "--dbn but no BatchNorm"
    fzm = []  # PLAN 7.24 W2: modules frozen on synthetic samples
    if a.syn_freeze_fe or a.syn_freeze_enc:
        assert not (a.syn_freeze_fe and a.syn_freeze_enc), "--syn-freeze-fe and --syn-freeze-enc are exclusive"
        assert not a.dbn and a.freeze == "none" and not a.lora, "--syn-freeze-* excludes --dbn / --freeze / --lora"
        fzm = [model.encoder.frontend_v] if a.syn_freeze_fe else [model.encoder]
        print(f"syn-freeze {'fe' if a.syn_freeze_fe else 'enc'}: {sum(p_.numel() for m_ in fzm for p_ in m_.parameters())} params frozen on synthetic samples", flush=True)
    print(f"syn-end {a.syn_end}", flush=True)
    sorder, ks, n_syn = [], 0, 0
    val = [r for role in a.val_role.split(",") for r in rows(a, role)]  # several roles: comma-separated
    vids = [(remap(r["video_path"]), seg(text_of(r), a.seg), remap(r["audio_path"]) if a.modality == "av" else None) for r in val]
    if a.freeze != "none":  # "decoder": attention decoder + its 3 output layers stay released; "encoder": the encoder does
        for p_ in getattr(model, a.freeze).parameters():
            p_.requires_grad_(False)
    if a.lora:
        print(f"LoRA r={a.lora} alpha={a.lora_alpha} on {add_lora(model, a.lora, a.lora_alpha)} linear layers", flush=True)
        model.to(dev)
    n_train = sum(p_.numel() for p_ in model.parameters() if p_.requires_grad)
    n_all = sum(p_.numel() for p_ in model.parameters())
    print(f"trainable {n_train} / {n_all} (freeze={a.freeze})", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / a.warmup if s < a.warmup else max(0.0, (a.updates - s) / (a.updates - a.warmup)))
    rng = random.Random(a.seed)
    order, k, step, best, t0 = [], 0, 0, None, time.time()
    R, Rprev = a.run_dir / "resume.pt", a.run_dir / "resume.prev.pt"
    resumed = False
    for cand in (R, Rprev):  # newest complete resume checkpoint (written to .tmp then renamed, so a file that exists is complete)
        if not cand.exists():
            continue
        st = torch.load(cand, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        step, k, order, best = st["step"], st["k"], st["order"], st["best"]
        sorder, ks, n_syn = st.get("sorder", []), st.get("ks", 0), st.get("n_syn", 0)
        rng.setstate(st["rng"]); random.setstate(st["py_rng"]); np.random.set_state(st["np_rng"])
        if aug_rng is not None:
            aug_rng.setstate(st["aug_rng"])
        torch.set_rng_state(st["torch_rng"]); torch.cuda.set_rng_state_all(st["cuda_rng"])
        t0 = time.time() - st["elapsed"]
        lines = [l for l in (a.run_dir / "train_log.jsonl").read_text().splitlines() if l.strip()] if (a.run_dir / "train_log.jsonl").exists() else []
        keep = [l for l in lines if json.loads(l).get("step", 0) <= step]  # drop log records of steps after the checkpoint
        (a.run_dir / "train_log.jsonl").write_text("".join(l + "\n" for l in keep))
        bj = a.run_dir / "best.json"
        if bj.exists() and json.loads(bj.read_text())["step"] > st.get("best_step", 0):  # best.pth written after the checkpoint: redo
            (a.run_dir / "best.pth").unlink(missing_ok=True); bj.unlink()
        print(f"resumed from {cand.name} at step {step}", flush=True); resumed = True
        break
    best_step = st["best_step"] if resumed else 0
    last_save = time.time()
    trace = open(a.trace_file, "a") if a.trace_file else None

    def rng_hash():
        h = hashlib.sha256()
        h.update(repr(rng.getstate()).encode()); h.update(repr(random.getstate()).encode()); h.update(np.random.get_state()[1].tobytes())
        if aug_rng is not None:
            h.update(repr(aug_rng.getstate()).encode())
        h.update(torch.get_rng_state().numpy().tobytes())
        for t_ in torch.cuda.get_rng_state_all():
            h.update(t_.numpy().tobytes())
        return h.hexdigest()[:16]

    def save_resume():
        st_ = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "k": k, "order": order,
               "best": best, "best_step": best_step, "sorder": sorder, "ks": ks, "n_syn": n_syn, "rng": rng.getstate(), "py_rng": random.getstate(), "np_rng": np.random.get_state(),
               "aug_rng": aug_rng.getstate() if aug_rng is not None else None, "torch_rng": torch.get_rng_state(),
               "cuda_rng": torch.cuda.get_rng_state_all(), "elapsed": time.time() - t0}
        tmp = a.run_dir / "resume.pt.tmp"; torch.save(st_, tmp)
        if R.exists():
            R.replace(Rprev)
        tmp.rename(R)

    log = open(a.run_dir / "train_log.jsonl", "a")
    if not resumed:
      log.write(json.dumps({"train_utts": len(tr), "val_utts": len(val), "seg": a.seg, "lr": a.lr, "updates": a.updates,
                            "accum": a.accum, "warmup": a.warmup, "seed": a.seed, "freeze": a.freeze,
                            "label_smoothing": a.label_smoothing, "trainable_params": n_train, "train_n": a.train_n, "modality": a.modality, "video_aug": a.video_aug, "no_time_mask": a.no_time_mask, "lora": a.lora, "lora_alpha": a.lora_alpha,
                            "aug_speed": a.aug_speed, "aug_trunc": a.aug_trunc, "aug_trunc_p": a.aug_trunc_p, "aug_affine": a.aug_affine,
                            "aug_photo": a.aug_photo, "aug_photo_wide": a.aug_photo_wide, "aug_p": a.aug_p, "extra_train_roles": a.extra_train_roles, "val_role": a.val_role}) + "\n"); log.flush()
    tr_losses = []  # per-update training loss since the last evaluation (logged as their mean)
    while step < a.updates:
        model.train(); opt.zero_grad(set_to_none=True); tot = 0.0
        for _ in range(a.accum):
            use_syn = False
            if ts and step >= a.syn_start and (a.syn_end <= 0 or step < a.syn_end):
                sh = a.syn_share * ((step - a.syn_start) / max(1, a.updates - a.syn_start) if a.syn_ramp else 1.0)
                use_syn = rng.random() < sh
            if use_syn:
                if ks >= len(sorder):
                    sorder = list(range(len(ts))); rng.shuffle(sorder); ks = 0
                p, ids, ap = ts[sorder[ks]]; ks += 1; n_syn += 1
            else:
                if k >= len(order):
                    order = list(range(len(tr))); rng.shuffle(order); k = 0
                p, ids, ap = tr[order[k]]; k += 1
            mom = [m_.momentum for m_ in bns] if (a.dbn and use_syn) else None
            if mom is not None:
                for m_ in bns: m_.momentum = 0.0
            if use_syn and fzm:
                for m_ in fzm: m_.eval(); m_.requires_grad_(False)
            v = load_tr(p) if p is not None else None
            w_ = (load_wav(ap, v.shape[0]) if ap else None) if v is not None else load_wav_full(ap)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ctc, ce, _ = forward_losses(model, v, ids, eos, dev, ls=a.label_smoothing, a=a, wav=w_)
                loss = (a.ctc_weight * ctc + (1 - a.ctc_weight) * ce) / a.accum
            if mom is not None:
                for m_, mo in zip(bns, mom): m_.momentum = mo
            loss.backward(); tot += float(loss)
            if use_syn and fzm:
                for m_ in fzm: m_.train(); m_.requires_grad_(True)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step(); step += 1; tr_losses.append(tot)
        if trace:
            trace.write(json.dumps({"step": step, "samples": order[k - a.accum:k] if k >= a.accum else None, "k": k, "rng": rng_hash()}) + "\n"); trace.flush()
        if step % a.eval_every == 0 or step == a.updates:
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                vl = sum(float(a.ctc_weight * c + (1 - a.ctc_weight) * e) for c, e, _ in (forward_losses(model, load(p), ids, eos, dev, ls=a.label_smoothing, a=a, wav=load_wav(ap, load(p).shape[0]) if ap else None) for p, ids, ap in vids if ids)) / len(vids)
                vw = decode_wer(model, units, load, val, a.val_beam, dev, a=a)
            rec = {"step": step, "train_loss": tot, "train_loss_mean": sum(tr_losses) / max(len(tr_losses), 1), "val_loss": vl, "val_wer": vw, "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0)}
            rec["syn_seen"] = n_syn; rec["syn_end"] = a.syn_end; rec["syn_freeze"] = "fe" if a.syn_freeze_fe else ("enc" if a.syn_freeze_enc else "")
            if best is None or (vw, vl) < best:
                best = (vw, vl); best_step = step; torch.save(plain_state(model) if a.lora else model.state_dict(), a.run_dir / "best.pth.tmp"); (a.run_dir / "best.pth.tmp").rename(a.run_dir / "best.pth")
                (a.run_dir / "best.json").write_text(json.dumps({"step": step, "val_wer": vw, "val_loss": vl}) + "\n")
                rec["best"] = True
            log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True); tr_losses = []
        if step < a.updates and ((a.resume_every_steps and step % a.resume_every_steps == 0) or
                                 (a.resume_every_min > 0 and time.time() - last_save > 60 * a.resume_every_min)):
            save_resume(); last_save = time.time()
        if a.stop_after and step == a.stop_after:  # resume test: simulate an interruption right after a resume checkpoint
            save_resume(); print(f"stop-after {step}", flush=True); return
    (a.run_dir / "train_done.json").write_text(json.dumps({"best_val_wer": best[0], "best_val_loss": best[1]}) + "\n")
    for f in (R, Rprev):  # training finished: the resume checkpoints (optimizer state etc.) are not kept
        f.unlink(missing_ok=True)


def wise(a):
    base = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    if any(k.startswith("_orig_mod.") for k in base):
        base = {k.replace("_orig_mod.", "", 1): v for k, v in base.items()}
    if any(k.startswith("model.backbone.") for k in base):
        base = {k.replace("model.backbone.", "", 1): v for k, v in base.items() if k.startswith("model.backbone.")}
    ft = None  # uniform soup of the --ft state dicts (one path = plain fine-tuned model), averaged in float32
    for path in a.ft:
        sd = torch.load(path, map_location="cpu", weights_only=False)
        assert set(base) == set(sd), set(base) ^ set(sd)
        if ft is None:
            ft, dt = {k: v.float() if v.is_floating_point() else v for k, v in sd.items()}, {k: v.dtype for k, v in sd.items()}
        else:
            for k, v in sd.items():
                if v.is_floating_point():
                    ft[k] += v.float()  # non-float tensors (BatchNorm num_batches_tracked, unused at inference): first model's
        del sd
    ft = {k: (v / len(a.ft)).to(dt[k]) if v.is_floating_point() else v for k, v in ft.items()}
    for al in a.alpha:
        sd = {k: ((1 - al) * base[k].float() + al * ft[k].float()).to(ft[k].dtype) if ft[k].is_floating_point() else ft[k] for k in ft}
        torch.save(sd, a.run_dir / f"wise_a{al}.pth")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("check-seg", "train", "wise"))
    ap.add_argument("--ckpt", required=True, help="released USR 2.0 checkpoint")
    ap.add_argument("--backbone", default="resnet_transformer_huge")
    ap.add_argument("--split-root", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--roles", nargs="+", default=["s3_val"])
    ap.add_argument("--train-role", default="s3_train")
    ap.add_argument("--val-role", default="s3_val")
    ap.add_argument("--seg", choices=("minpiece", "longest"), default="minpiece")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--updates", type=int, default=2000)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--val-beam", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--freeze", choices=("none", "decoder", "encoder"), default="none")
    ap.add_argument("--lora", type=int, default=0, help="train: LoRA rank on all attention / feed-forward linears (0 = full fine-tune)")
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--train-n", type=int, default=0, help="use a random subset of N training sentences (0 = all)")
    ap.add_argument("--resume-every-min", type=float, default=0, help="train: save a resume checkpoint (model, optimizer, scheduler, data order, all RNG states) every M minutes at an optimizer-step boundary; training restarts from the newest one (0 = off)")
    ap.add_argument("--resume-every-steps", type=int, default=0, help="train (tests): also save a resume checkpoint every N updates")
    ap.add_argument("--stop-after", type=int, default=0, help="train (resume test): save a resume checkpoint and exit after this update")
    ap.add_argument("--trace-file", type=Path, default=None, help="train (resume test): per-update sample indices and RNG-state hash")
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--extra-train-jsonl", nargs="*", default=[], help="train: extra training rows (video_path + raw_sentence/transcript) from these manifests")
    ap.add_argument("--syn-jsonl", default="", help="PLAN 7.22 D: synthetic rows sampled at --syn-share, outside the real order")
    ap.add_argument("--syn-share", type=float, default=0.0)
    ap.add_argument("--syn-start", type=int, default=0)
    ap.add_argument("--syn-ramp", action="store_true")
    ap.add_argument("--dbn", action="store_true")
    ap.add_argument("--syn-end", type=int, default=0, help="PLAN 7.24 W3: synthetic rows only for steps < N (0 = off)")
    ap.add_argument("--syn-freeze-fe", action="store_true", help="PLAN 7.24 W2: visual front-end frozen (eval, no grad) on synthetic samples")
    ap.add_argument("--syn-freeze-enc", action="store_true", help="PLAN 7.24 W2: whole encoder frozen (eval, no grad) on synthetic samples")
    ap.add_argument("--extra-train-roles", nargs="*", default=[],
                    help="train: further roles appended to --train-role (e.g. other patients' recordings); val unchanged")
    ap.add_argument("--ctc-weight", type=float, default=0.1, help="train: loss = w * CTC + (1 - w) * CE (the released recipe: 0.1)")
    ap.add_argument("--no-time-mask", action="store_true", help="train: with --video-aug, random crop only (no time masking)")
    ap.add_argument("--aug-speed", default="", help="train (.npz inputs, with --video-aug): playback-rate range lo,hi")
    ap.add_argument("--aug-trunc", type=float, default=0.0, help="train: max seconds dropped at each clip end (hold-to-talk)")
    ap.add_argument("--aug-trunc-p", type=float, default=0.5)
    ap.add_argument("--aug-affine", default="", help="train: smooth shake std roll_deg,trans_px,scale_frac on the 96 box")
    ap.add_argument("--aug-photo", action="store_true", help="train: brightness / contrast / gamma / blur / noise")
    ap.add_argument("--aug-photo-wide", action="store_true", help="train (PLAN 7.24 L3): photometric contrast x0.7-1.6, brightness +-35")
    ap.add_argument("--aug-p", type=float, default=0.8, help="train: probability per clip of the affine and photometric families")
    ap.add_argument("--video-aug", action="store_true", help="train: Auto-AVSR video augmentation (random crop 88 + AdaptiveTimeMask(10, 25))")
    ap.add_argument("--modality", choices=("v", "av"), default="v", help="train: v = lip reading; av = video + audio (audio_path)")
    ap.add_argument("--stream-chunk", type=int, default=0, help="train/val: block-wise attention masks of this many frames (0 = off)")
    ap.add_argument("--stream-left", type=int, default=-1, help="previous chunks visible (-1 = all past)")
    ap.add_argument("--stream-right", type=int, default=0, help="next chunks visible (look-ahead; 0 = none)")
    ap.add_argument("--val-decode", choices=("beam", "ctc_greedy"), default="beam",
                    help="val WER for checkpoint choice: beam (decoder 0.9 + CTC 0.1) or CTC greedy (with the stream masks if any)")
    ap.add_argument("--ft", type=Path, nargs="+", help="wise: fine-tuned state dict(s) (best.pth); several = uniform soup first")
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    a = ap.parse_args()
    a.run_dir.mkdir(parents=True, exist_ok=True)
    {"check-seg": check_seg, "train": train, "wise": wise}[a.mode](a)


if __name__ == "__main__":
    main()
