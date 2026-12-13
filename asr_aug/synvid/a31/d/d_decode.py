#!/usr/bin/env python3
"""PLAN 7.31.7 D (arXiv 2612.05183 Sec. 6 defect probes): a24x_decode.py + DEFECT views, each applied to the 96 grey crop before the 88
centre crop, deterministic per clip (seed crc32(clip key)): j1 / j3 per-frame Gaussian jitter (shift sigma 1 / 3 px, bilinear, edge),
st5 5 Hz stutter (every 5th frame repeats the previous), br6 per-frame brightness x U(0.94, 1.06), mb3 mouth blur (Gaussian sigma 3 inside
the central 48 x 48 mouth box, feathered), md60 mouth box darkened to 60 %, ds0.5 / ds0.67 / ds0.4 downscale-then-upscale (bilinear; 0.67
and 0.4 = synthetic C2 / V7 mouth px over in-home, 7.31.3), jq30 JPEG quality 30, lp2 Gaussian low-pass sigma 2.
Original docstring: A23 (PLAN 7.23 screener tests 2 and 4): usr2_eval.py decoding with multi-view test-time augmentation and label-free
BatchNorm statistics adaptation of the visual front end. Model loading, BatchBeamSearch, LADDER and n-best dedup are copied from
usr2_eval.py; with --views id --bn stock the output reproduces usr2_eval (same normalized_prediction).

Views (pre-registered): id | sp0.9 sp1.1 (playback-rate resample, the index rule of s3d_video.train_tensor) | sx-3 sx+3 sy-3 sy+3
(88 window shifted 3 px) | trs2 tre2 (drop first / last 2 frames). Each view: encoder -> beam search -> <= nbest-keep distinct
candidates with token ids. Ensemble: union keyed by normalised text; final score = mean over views of the FORCED score
(1-ctc_w)*decoder log p(y+eos|enc) + ctc_w*full-sequence CTC log-lik (= BatchBeamSearch h.score of an ended hypothesis, length
bonus 0). --check-forced N validates that identity on the first N clips (hard fail if max abs diff > 0.05); hypotheses that
hit the length cap (eos appended unscored by BatchBeamSearch, len(tokens) >= maxlen-1) and CTC-infeasible ones (|score| > 1e6)
are excluded from the check and counted in forced_check.skipped_degenerate.
BN modes (views must be id; no labels): stock | perclip (own clip) | sameday (all clips of the date; offline roles: whole role) |
causal (same-date clips with time_ny strictly earlier; none or offline role -> stock). Adapted stats = cumulative average of the
per-clip batch statistics of the visual-front-end BatchNorms (reset_running_stats, momentum=None, BN alone in train mode).
usage: python a23_decode.py --ckpt X.pth --split-root SR --roles r1 r2 --run-dir OUT --views id,sp0.9 --bn stock --home-manifest M.jsonl
outputs: OUT/evaluation/<role>.predictions.json (usr2_eval fields + frames, views, bn_n_adapt), OUT/summary.json (counts only).
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

USR2 = Path(os.environ.get("USR2_ROOT", "/scratch/th3482/projects/auto-avsr/third_party/usr2"))
SRC = Path(os.environ.get("DASR_SRC", "/scratch/th3482/projects/auto-avsr/worktree_semg_pat_runs4/Dysarthric_ASR/updated/src"))
VIEWS_ALL = ["id", "sp0.9", "sp1.1", "sx-3", "sx+3", "sy-3", "sy+3", "trs2", "tre2"]
PHOTO = ["pm", "pm_all", "pmx", "pmh", "b-24", "b-12", "b+12", "b+24", "c0.75", "c0.87", "c1.15", "c1.30", "g0.70", "g1.42"]  # PLAN 7.24 L2
DEFECT = ["j1", "j3", "st5", "br6", "mb3", "md60", "ds0.5", "ds0.67", "ds0.4", "jq30", "lp2"]  # PLAN 7.31.7
VIEWS_ALL = VIEWS_ALL + PHOTO + DEFECT
MAPS = None
UV96 = np.arange(96, dtype=np.float64)


def oof_mask(d):
    """(T,96,96) bool, box pixels whose devcrop warp source lies outside the camera image (a23_crop.geom)."""
    M = d["matrix"].astype(np.float64); C = d["center"].astype(np.float64); W = float(d["width"]); H = float(d["height"])
    out = np.zeros((len(M), 96, 96), bool); fin = np.isfinite(M).all((1, 2)) & np.isfinite(C).all(1)
    for t in np.where(fin)[0]:
        px, py = np.meshgrid(int(round(C[t, 0] - 48)) + UV96, int(round(C[t, 1] - 48)) + UV96)
        inv = np.linalg.inv(M[t, :, :2]); dx, dy = px - M[t, 0, 2], py - M[t, 1, 2]
        sx = inv[0, 0] * dx + inv[0, 1] * dy; sy = inv[1, 0] * dx + inv[1, 1] * dy
        out[t] = (sx < 0) | (sx >= W) | (sy < 0) | (sy >= H)
    return out


def defect_view(g, name, key):
    """PLAN 7.31.7 defect probe on gray96 g (T,96,96), deterministic per clip."""
    import zlib, io
    from scipy import ndimage
    from PIL import Image
    rng = np.random.default_rng(zlib.crc32(key.encode())); x = g.astype(np.float64); T = len(x)
    if name in ("j1", "j3"):
        sd = float(name[1:]); d = rng.normal(0, sd, (T, 2))
        x = np.stack([ndimage.shift(x[t], d[t], order=1, mode="nearest") for t in range(T)])
    elif name == "st5":
        idx = np.arange(T); idx[4::5] = idx[3::5][:len(idx[4::5])]; x = x[idx]
    elif name == "br6":
        x = x * rng.uniform(0.94, 1.06, (T, 1, 1))
    elif name in ("mb3", "md60"):
        m = np.zeros((96, 96)); m[24:72, 24:72] = 1.0; m = ndimage.gaussian_filter(m, 3)
        y = np.stack([ndimage.gaussian_filter(f, 3) for f in x]) if name == "mb3" else x * 0.6
        x = x * (1 - m) + y * m
    elif name.startswith("ds"):
        f = float(name[2:]); n = max(8, int(round(96 * f)))
        x = np.stack([np.asarray(Image.fromarray(np.clip(fr, 0, 255).astype(np.uint8)).resize((n, n), Image.BILINEAR).resize((96, 96), Image.BILINEAR), np.float64) for fr in x])
    elif name == "jq30":
        out = []
        for fr in x:
            b = io.BytesIO(); Image.fromarray(np.clip(fr, 0, 255).astype(np.uint8)).save(b, "JPEG", quality=30); out.append(np.asarray(Image.open(b), np.float64))
        x = np.stack(out)
    elif name == "lp2":
        x = np.stack([ndimage.gaussian_filter(f, 2) for f in x])
    return np.clip(x, 0, 255).astype(g.dtype)


def photo_view(g, name, role, key, path):
    """PLAN 7.24 L2 photometric view of gray96 g (T,96,96); identity for every non-photometric view."""
    if name in DEFECT:
        return defect_view(g, name, key)
    if name not in PHOTO:
        return g
    d = np.load(path, allow_pickle=True); miss = d["missing"].astype(bool); oof = oof_mask(d)
    assert len(miss) == len(g), (key, len(miss), len(g))
    sel = (~miss)[:, None, None] & ~oof
    cl = MAPS["clips"].get(role, {})
    if key not in cl:  # no valid pixel in the clip (L1 skipped it): nothing to map
        return g
    m_c, s_c = cl[key]; ref = MAPS["ref"]
    if name in ("pm", "pm_all", "pmx", "pmh"):
        if name == "pmx":
            assert role == "a20_home"; m_c, s_c = MAPS["clips"][role][MAPS["pmx_source"][key]]
        if name == "pmh":
            assert role != "a20_home"
        R = {"pm": ref["ref_real"], "pm_all": ref["ref_all"], "pmx": ref["ref_real"], "pmh": ref["home_median"]}[name]
        f = lambda x: (x - m_c) * (R["s"] / s_c) + R["m"]
    elif name[0] == "b":
        f = lambda x: x + float(name[1:])
    elif name[0] == "c":
        f = lambda x: (x - m_c) * float(name[1:]) + m_c
    else:
        f = lambda x: 255.0 * (np.clip(x, 0, 255) / 255.0) ** float(name[1:])
    h = g.copy(); h[sel] = np.clip(f(g[sel].astype(np.float64)), 0, 255).astype(g.dtype)
    return h
KEEP_FILE = 40


def remap(p):
    m = os.environ.get("DATA_REMAP")
    if not m:
        return p
    old, new = m.split("=", 1)
    return new + p[len(old):] if p.startswith(old) else p


def ckey(rel):
    return rel.split("/")[-1].removesuffix(".npz")


def view_gray(g, name):
    """gray96 (T,96,96) float32 -> (T,88,88) uint-range float for the view (normalise() applied by the caller)."""
    T = g.shape[0]
    if name == "id" or name in PHOTO or name in DEFECT:  # photometric / defect views are applied before view_gray (photo_view)
        return g[:, 4:92, 4:92]
    if name.startswith("sp"):  # same index rule as s3d_video.train_tensor (speed): rate f -> n = round(T/f), idx = round(arange(n)*f)
        f = float(name[2:]); n = max(2, int(round(T / f)))
        return g[np.clip(np.round(np.arange(n) * f).astype(int), 0, T - 1)][:, 4:92, 4:92]
    if name[:2] in ("sx", "sy"):
        d = int(name[2:]); assert abs(d) == 3
        return g[:, 4:92, 4 + d:92 + d] if name[1] == "x" else g[:, 4 + d:92 + d, 4:92]
    if name == "trs2":
        return (g[2:] if T > 4 else g)[:, 4:92, 4:92]
    if name == "tre2":
        return (g[:-2] if T > 4 else g)[:, 4:92, 4:92]
    raise ValueError(name)


def edits(r, h):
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


def forced_scores(model, feat, ys, ctc_w, sos, eos, subsequent_mask, dev):
    """(1-ctc_w)*decoder log p(y+eos | feat) + ctc_w * CTC log p(y | feat) for each token-id list in ys (no sos/eos) = the
    BatchBeamSearch h.score of the ended hypothesis [sos]+y+[eos] (length bonus 0): the CTC prefix-score deltas telescope to
    r_sum at the last frame (= full-sequence CTC log-lik) at the eos step."""
    outs = []
    lp = model.ctc_v.log_softmax(feat.unsqueeze(0))[0]  # (T,V), as CTCPrefixScorer.batch_init_state
    T = lp.shape[0]
    for i0 in range(0, len(ys), 24):
        c = ys[i0:i0 + 24]; B = len(c); L = max(len(y) for y in c) + 1
        yin = torch.full((B, L), eos, dtype=torch.long); yout = torch.full((B, L), eos, dtype=torch.long)
        for b, y in enumerate(c):
            yin[b, 0] = sos
            if y:
                yin[b, 1:1 + len(y)] = torch.tensor(y); yout[b, :len(y)] = torch.tensor(y)
        yin, yout = yin.to(dev), yout.to(dev)
        ln = torch.tensor([len(y) + 1 for y in c], device=dev)
        h, _ = model.decoder(yin, subsequent_mask(L, device=dev).unsqueeze(0), feat.unsqueeze(0).expand(B, -1, -1), None)
        logp = torch.log_softmax(model.decoder.out_layer_v(h), dim=-1)
        tok = logp.gather(2, yout.unsqueeze(2)).squeeze(2)
        dec = (tok * (torch.arange(L, device=dev)[None] < ln[:, None])).sum(1)
        tg = torch.tensor([t for y in c for t in y], dtype=torch.long, device=dev)
        nll = F.ctc_loss(lp.unsqueeze(1).expand(T, B, -1).contiguous(), tg, torch.full((B,), T, dtype=torch.long, device=dev),
                         torch.tensor([len(y) for y in c], dtype=torch.long, device=dev), blank=0, reduction="none", zero_infinity=False)
        ctc = torch.nan_to_num(-nll, nan=-1e10, neginf=-1e10, posinf=-1e10).clamp(min=-1e10)
        outs.append(((1.0 - ctc_w) * dec + ctc_w * ctc).double().cpu())
    return torch.cat(outs).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--backbone", default="resnet_transformer_huge")
    ap.add_argument("--split-root", type=Path, required=True)
    ap.add_argument("--roles", nargs="+", required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--beam", type=int, default=10)
    ap.add_argument("--ctc-weight", type=float, default=0.1)
    ap.add_argument("--nbest", type=int, default=5)
    ap.add_argument("--nbest-keep", type=int, default=20)
    ap.add_argument("--views", default="id")
    ap.add_argument("--bn", choices=("stock", "perclip", "sameday", "causal"), default="stock")
    ap.add_argument("--home-manifest", type=Path, default=None)
    ap.add_argument("--check-forced", type=int, default=0)
    ap.add_argument("--maps", type=Path, default=None, help="PLAN 7.24 L2: a24x/l/maps.json (needed by the photometric views)")
    a = ap.parse_args()
    views = a.views.split(",")
    assert all(v in VIEWS_ALL for v in views), views
    assert a.bn == "stock" or views == ["id"], "BN modes decode with views=id only"
    global MAPS
    if any(v in PHOTO for v in views):
        assert len(views) == 1 and a.maps, "photometric views: one view per call, --maps required"
        MAPS = json.loads(a.maps.read_text())
    sys.path.insert(0, str(USR2)); sys.path.insert(1, str(SRC))
    sys.path.insert(2, os.environ.get("V1_CODE", "/scratch/pa2753/synvid/v1/code"))
    import s3d_video
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from espnet.asr.asr_utils import parse_hypothesis
    from espnet.nets.batch_beam_search import BatchBeamSearch
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
    from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask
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
    NV = len(UNIGRAM1000_LIST); SOS = EOS = NV - 1
    scorers = model.scorers(); scorers["length_bonus"] = LengthBonus(NV)
    _bs = {}

    def make_bs(beam):
        if beam not in _bs:
            _bs[beam] = BatchBeamSearch(beam_size=beam, vocab_size=NV,
                                        weights=dict(decoder=1.0 - a.ctc_weight, ctc=a.ctc_weight, length_bonus=0.0), scorers=scorers,
                                        sos=SOS, eos=EOS, token_list=UNIGRAM1000_LIST,
                                        pre_beam_score_key=None if a.ctc_weight == 1.0 else "decoder").to(dev)
        return _bs[beam]
    LADDER = [(a.beam, 1.0), (a.beam, 0.4), (min(a.beam, 20), 0.4), (min(a.beam, 10), 0.4)]
    keep = max(a.nbest, a.nbest_keep)

    # ---- BatchNorm of the visual front end (encoder.frontend_v: Conv3dResNet = frontend3D BatchNorm3d + trunk ResNet BatchNorm2d)
    bns = [(n, m) for n, m in model.encoder.frontend_v.named_modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    print(f"visual front-end BatchNorm modules: {len(bns)}", [n for n, _ in bns], flush=True)
    stock = [(m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone()) for _, m in bns]

    def set_stock():
        for (_, m), (mu, var, nb) in zip(bns, stock):
            m.running_mean.copy_(mu); m.running_var.copy_(var); m.num_batches_tracked.copy_(nb)

    def x88(g):  # id view -> model input (1,T,88,88)
        return s3d_video.normalise(view_gray(g, "id")).unsqueeze(0).to(dev)

    stat_cache = {}

    def clip_stats(key, path):
        """Batch statistics of one clip: BN alone in train mode, momentum=None, first batch => running = batch (unbiased var).
        Cached by file path (clip keys are basenames and may repeat across roles)."""
        key = str(path)
        if key not in stat_cache:
            for _, m in bns:
                m.reset_running_stats(); m.momentum = None; m.train()
            with torch.no_grad():
                model.encoder.frontend_v(x88(s3d_video.load_gray(path)))
            stat_cache[key] = [(m.running_mean.clone(), m.running_var.clone()) for _, m in bns]
            for _, m in bns:
                m.momentum = 0.1; m.eval()
            set_stock()
        return stat_cache[key]

    def adapt(keys, paths):
        """Running stats := cumulative average (equal weight per clip) of the per-clip batch statistics."""
        sts = [clip_stats(k, paths[k]) for k in keys]
        for i, (_, m) in enumerate(bns):
            m.running_mean.copy_(torch.stack([s[i][0] for s in sts]).mean(0))
            m.running_var.copy_(torch.stack([s[i][1] for s in sts]).mean(0))
            m.num_batches_tracked.fill_(len(keys))

    verified = [False]

    def verify_cumulative(keys, paths):
        """One-off check: BN's own sequential cumulative average (momentum=None) == the mean of the stored per-clip stats."""
        for _, m in bns:
            m.reset_running_stats(); m.momentum = None; m.train()
        with torch.no_grad():
            for k in keys:
                model.encoder.frontend_v(x88(s3d_video.load_gray(paths[k])))
        seq = [(m.running_mean.clone(), m.running_var.clone()) for _, m in bns]
        for _, m in bns:
            m.momentum = 0.1; m.eval()
        adapt(keys, paths)
        d = max(max((m.running_mean - s[0]).abs().max().item(), (m.running_var - s[1]).abs().max().item()) for (_, m), s in zip(bns, seq))
        print(f"BN cumulative-average check over {len(keys)} clips: max abs diff {d:.2e}", flush=True)
        assert d < 1e-3, d
        set_stock()

    def forced(feat, ys):
        return forced_scores(model, feat, ys, a.ctc_weight, SOS, EOS, subsequent_mask, dev)

    def beam_search(feat):
        for level, (beam, mlr) in enumerate(LADDER):
            try:
                return make_bs(beam)(x=feat, modality="v", maxlenratio=mlr, minlenratio=0.0), level
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if level == len(LADDER) - 1:
                    raise

    def cands_of(hyps):
        cands, seen = [], set()
        for h in hyps:
            t, _, _, _ = parse_hypothesis(h.asdict(), UNIGRAM1000_LIST)
            t = t.replace("<eos>", "").replace("▁", " ").strip()
            nt = " ".join(normalize(t).split())
            if nt in seen:
                continue
            seen.add(nt); cands.append((t, nt, float(h.score), h.yseq.tolist()[1:-1]))
            if len(cands) == keep:
                break
        return cands

    homeinfo = {}
    if a.home_manifest:
        for l in a.home_manifest.read_text().splitlines():
            r = json.loads(l); homeinfo[ckey(r["rel_path"])] = (r.get("date"), r.get("time_ny"))

    def tkey(s):
        try:
            return datetime.fromisoformat(s).timestamp()
        except Exception:
            return None

    a.run_dir.mkdir(parents=True, exist_ok=True); (a.run_dir / "evaluation").mkdir(exist_ok=True)
    summ = {"ckpt": a.ckpt, "beam": a.beam, "ctc_weight": a.ctc_weight, "views": views, "bn": a.bn, "n_bn_modules": len(bns),
            "bn_module_names": [n for n, _ in bns], "missing": rep.missing_keys, "unexpected": rep.unexpected_keys, "roles": {}}
    chk = {"clips": 0, "cands": 0, "max_abs": 0.0, "skipped_degenerate": 0}
    t0 = time.time()
    for role in a.roles:
        done = a.run_dir / "evaluation" / f"{role}.predictions.json"
        if done.exists():
            out = json.loads(done.read_text())
            e, w = sum(x["edit_distance"] for x in out), sum(x["reference_words"] for x in out)
            summ["roles"][role] = {"edits": e, "words": w, "wer": round(100 * e / max(w, 1), 2)}
            print(role, summ["roles"][role], "(existing predictions)", flush=True)
            continue
        rows = [json.loads(l) for l in (a.split_root / "roles" / f"{role}.jsonl").read_text().splitlines()]
        paths = {ckey(r["rel_path"]): remap(r["video_path"]) for r in rows}
        info = {k: homeinfo.get(k, (None, None)) for k in paths}
        tsec = {k: tkey(info[k][1]) if info[k][1] else None for k in paths}
        last_adapt = [None]
        out = []
        for r in rows:
            key = ckey(r["rel_path"]); date, tm = info[key]
            nad = 0
            if a.bn != "stock":
                if a.bn == "perclip":
                    ad = [key]
                elif a.bn == "sameday":  # offline roles (no date): the whole role = one session
                    ad = [k for k in paths if info[k][0] == date] if date else list(paths)
                else:  # causal: strictly earlier clips of the same date; offline roles have no time order -> stock
                    ad = [k for k in paths if date and tsec[key] is not None and info[k][0] == date and tsec[k] is not None
                          and tsec[k] < tsec[key]]
                nad = len(ad)
                if ad != last_adapt[0]:
                    set_stock()
                    if ad:
                        if not verified[0] and len(ad) >= 2:
                            verify_cumulative(ad[:5], paths); verified[0] = True; set_stock()
                        adapt(ad, paths)
                    last_adapt[0] = ad
            g = s3d_video.load_gray(paths[key])
            T = g.shape[0]
            feats, vres, lv, vlev = {}, {}, 0, {}
            with torch.no_grad():
                for vn in views:
                    x = s3d_video.normalise(view_gray(photo_view(g, vn, role, key, paths[key]), vn)).unsqueeze(0).to(dev)
                    feat = model.encoder(xs_v=x, masks=None).squeeze(0)
                    hyps, level = beam_search(feat)
                    lv = max(lv, level); vlev[vn] = level; vres[vn] = cands_of(hyps); feats[vn] = feat
                if chk["clips"] < a.check_forced:
                    chk["clips"] += 1
                    for vn in views:
                        cs = vres[vn]; fs = forced(feats[vn], [c[3] for c in cs])
                        maxlen = max(1, int(LADDER[vlev[vn]][1] * feats[vn].shape[0]))
                        for c, f in zip(cs, fs):
                            # BatchBeamSearch.post_process appends eos WITHOUT scoring it to every running hypothesis at the last
                            # step (len(tokens) == maxlen - 1): their h.score has no eos term and a prefix (not full) CTC score,
                            # so they are not comparable (measured on a toy model: diffs up to 45). Skipped like the 1e10 CTC ones.
                            if abs(c[2]) > 1e6 or abs(f) > 1e6 or len(c[3]) >= maxlen - 1:
                                chk["skipped_degenerate"] += 1; continue
                            chk["cands"] += 1; chk["max_abs"] = max(chk["max_abs"], abs(c[2] - f))
                    print(f"forced-vs-h.score check: clips {chk['clips']} cands {chk['cands']} max abs diff {chk['max_abs']:.4g}", flush=True)
                    if chk["max_abs"] > 0.05:
                        print("FAIL: forced score does not match h.score", flush=True); sys.exit(3)
                if len(views) == 1:
                    cands = [(c[0], c[1], c[2]) for c in vres[views[0]]]
                else:
                    uni = {}
                    for vn in views:
                        for c in vres[vn]:
                            uni.setdefault(c[1], c)
                    ucs = list(uni.values()); ys = [c[3] for c in ucs]
                    tot = np.zeros(len(ucs))
                    for vn in views:
                        tot += np.array(forced(feats[vn], ys))
                    tot /= len(views)
                    order = np.argsort(-tot, kind="stable")[:KEEP_FILE]
                    cands = [(ucs[i][0], ucs[i][1], float(tot[i])) for i in order]
            del feats
            torch.cuda.empty_cache()
            text = cands[0][0]
            ref, hyp = normalize(r["raw_sentence"]).split(), normalize(text).split()
            nref = " ".join(ref)
            s, d, i = edits(ref, hyp)
            out.append(dict(rel_path=r["rel_path"], position=r.get("position"), ground_truth=r["raw_sentence"], prediction=text,
                            normalized_ground_truth=nref, normalized_prediction=" ".join(hyp), edit_distance=s + d + i,
                            reference_words=len(ref), substitutions=s, deletions=d, insertions=i, oom_fallback=lv > 0, decode_level=lv,
                            decode_setting=f"beam{LADDER[lv][0]}/maxlenratio{LADDER[lv][1]}",
                            nbest=[c[0] for c in cands], nbest_scores=[round(c[2], 4) for c in cands],
                            sent_correct_at1=cands[0][1] == nref, sent_correct_atN=any(c[1] == nref for c in cands[:a.nbest]),
                            frames=T, bn_n_adapt=nad,
                            views={vn: {"text": vres[vn][0][1], "score": round(vres[vn][0][2], 4)} for vn in views}))
        tmp = done.with_suffix(".json.tmp"); tmp.write_text(json.dumps(out, indent=1)); tmp.replace(done)  # atomic: restart-safe
        e, w = sum(x["edit_distance"] for x in out), sum(x["reference_words"] for x in out)
        summ["roles"][role] = {"clips": len(out), "edits": e, "words": w, "wer": round(100 * e / max(w, 1), 2),
                               "oom_fallback_utts": sum(1 for x in out if x["oom_fallback"]),
                               "sent_acc@1": round(100 * sum(1 for x in out if x["sent_correct_at1"]) / len(out), 2),
                               f"sent_acc@{a.nbest}": round(100 * sum(1 for x in out if x["sent_correct_atN"]) / len(out), 2)}
        print(role, summ["roles"][role], f"{time.time() - t0:.0f}s", flush=True)
    summ["forced_check"] = chk
    (a.run_dir / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")


if __name__ == "__main__":
    main()
