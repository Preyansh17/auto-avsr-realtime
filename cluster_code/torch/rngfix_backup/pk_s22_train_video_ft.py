"""Fine-tuned VideoMAE on kicker crops over the last frames (P1-2 follow-up after the frozen L3 test failed).

L3 pooled frozen whole-frame tube embeddings and scored below chance. Here the model sees a square crop
around the kicker (2.5x the kicker's box height, union of the tracked boxes in tracks/raw_p20.csv) for the
last 16 frames, sampled about 30 fps (stride round(fps / 30)), and is fine-tuned end to end on kick and
keeper direction. Mirroring: frames flipped horizontally with left / right labels swapped (training
augmentation and test-time averaging). Folds: GroupKFold(5, shuffle=True, random_state=seed) by source_id;
the private predictions average the 5 fold models.

  --prep   (CPU) writes features/vft_crops.npy (clips, 16, 224, 224, 3) uint8 and vft_clips.npy
  --train  (GPU) writes oof/<name>__videomae.csv and preds/<name>__videomae.csv

E1 (PLAN sec. 17.2), pose-guided fusion: --prep-pose writes features/vft_pose.npy, the ViTPose keypoints of the
kicker and keeper (boxes of tracks/raw_p20.csv matched to features/raw_p20_vitpose) at the 9 sampled pose frames,
in the crop's coordinates ([-1, 1] across the crop), with confidence and seconds before the last frame.
--fusion trains VideoMAE + one cross-attention block (256-d, 4 heads) where pose tokens attend to the video patch
tokens; the heads see [pooled video, attended pose, foot]. --fusion --no-pose is the identical video-only control
(same head and foot input). --mid-aux W adds a middle-vs-side logit trained with BCE at weight W (prediction uses
the 3-class head only).

R8 (PLAN sec. 17.1): --split-seed sets the fold split apart from the model seed (default: the model seed, as
before); every --train run saves each fold model with its metadata and predictions under
features/vft_ckpt/<name>/fold<k> (--no-ckpt for throwaway runs; about 1.7 GB per VideoMAE-B run);
--reload rebuilds the fold models from those checkpoints and checks that they reproduce the stored validation and
private predictions within --tol (no member files written). Input side and normalisation come from the checkpoint's
preprocessor_config.json (V-JEPA 2: 256 px, so the 224 px crops are resized; VideoMAE: 224 px, ImageNet statistics,
unchanged).

Sec. 19 (2026-10-30): --full trains one model on all 1300 public clips (no validation fold) and writes only
preds/<name>__videomae.csv; its OOF partner is the CV run of the same recipe (scripts/pair_full.py). --train-frac F
keeps a random fraction F of each fold's training sources (validation fold unchanged): a learning-curve check of
what the extra 20 % of data in --full is worth.

Usage: python scripts/train_video_ft.py --prep [--workers 16]
       python scripts/train_video_ft.py --train [--name vft_p20] [--epochs 8] [--seed 0]
       python scripts/train_video_ft.py --prep-pose
       python scripts/train_video_ft.py --train --fusion [--no-pose] [--mid-aux 0.25] --name vfuse_s0
       python scripts/train_video_ft.py --train --name X [...]; then the same command with --reload instead of --train
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pk.common import FEAT, GK, KICK, OUTER_TAG, ROOT, clip_path, folds, load_meta, save_member, template  # noqa: E402

# X9: PK_VFT_T (frames) and PK_VFT_SCALE (crop side / box height) override the defaults; crop files then carry _t<T> / _s<scale>.
T, S = int(os.environ.get("PK_VFT_T", 16)), int(os.environ.get("PK_VFT_S", 224))  # 18.4 #3: PK_VFT_S=384 crops from source
SCALE = float(os.environ.get("PK_VFT_SCALE", 2.5))
FLOW_CLIP = 20.0  # vft_flow.npy stores (dx, dy) in crop pixels clipped to +/- this, as int8 * 127 / FLOW_CLIP
MODEL = "MCG-NJU/videomae-base-finetuned-kinetics"
# E3 (PLAN sec. 17.2): PK_VFT_WINDOW=W samples the T frames nearest to evenly spaced times over the last W seconds
# (by timestamp, so every fps covers the same span; low fps repeats frames) instead of a stride of round(fps / 30).
# Crops go to vft_crops_w<ms>.npy.
WINDOW = float(os.environ["PK_VFT_WINDOW"]) if os.environ.get("PK_VFT_WINDOW") else None
SWAP = [2, 1, 0]  # left <-> right for both kick and keeper labels
CKPT = FEAT / "vft_ckpt"
IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
# X10: --model vjepa2.1-vitg-384 builds the official V-JEPA 2.1 ViT-g encoder (facebookresearch/vjepa2 code, not in
# transformers) + an attentive-probe head trained from scratch. Repo checkout and checkpoint paths come from the env.
V21 = "vjepa2.1-vitg-384"
# X11 test-time views (temporal shift in sampled frames, crop side / kicker height); scale 2.7 only unshifted
TTA_VIEWS = [(0, 2.5), (1, 2.5), (2, 2.5), (0, 2.3), (1, 2.3), (2, 2.3), (0, 2.7)]
TTA_SETS = {"tta3": [0, 1, 2], "ttas": [0, 3, 6], "tta7": list(range(7))}  # member suffix -> averaged views
VMV2 = "OpenGVLab/VideoMAEv2-giant"  # X14: --model with this id builds vmv2_model (224 px, 16 frames, ImageNet stats)
V21_REPO = os.environ.get("PK_VJEPA_REPO", "")
V21_PT = os.environ.get("PK_VJEPA21_PT", "")


def v21_model(n_out, grad_ckpt=False, load=True):
    """V-JEPA 2.1 ViT-g 384 encoder (pretrained target_encoder weights unless load=False) + AttentiveClassifier."""
    import torch
    from torch import nn

    sys.path.insert(0, V21_REPO)
    try:  # the repo only needs timm's drop_path (rate 0 here); the pinned pk env has no timm
        import timm  # noqa: F401
    except ImportError:
        import types

        def drop_path(x, drop_prob=0.0, training=False):
            assert drop_prob == 0.0 or not training, "drop_path > 0 needs timm"
            return x

        mods = {n: types.ModuleType(n) for n in ("timm", "timm.models", "timm.models.layers")}
        mods["timm.models.layers"].drop_path = drop_path
        sys.modules.update(mods)
    from app.vjepa_2_1.models import vision_transformer as vit
    from src.models.attentive_pooler import AttentiveClassifier

    class V21(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = vit.vit_giant_xformers(
                patch_size=16, img_size=(384, 384), num_frames=64, tubelet_size=2, use_sdpa=True, use_SiLU=False,
                wide_SiLU=True, uniform_power=False, use_rope=True, img_temporal_dim_size=1, interpolate_rope=True,
                use_activation_checkpointing=grad_ckpt)
            if load:  # same key handling as the repo's src/hub/backbones.py
                sd = torch.load(V21_PT, map_location="cpu", weights_only=False)["target_encoder"]
                sd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()}
                self.backbone.load_state_dict(sd, strict=True)
            self.head = AttentiveClassifier(embed_dim=self.backbone.embed_dim, num_heads=16, depth=4,
                                            num_classes=n_out, use_activation_checkpointing=grad_ckpt)

        def forward(self, x):  # x: B T C H W
            return self.head(self.backbone(x.transpose(1, 2)))

    return V21()


def vmv2_model(n_out, grad_ckpt=False, load=True):
    """X14: VideoMAE V2 ViT-g/14 encoder (OpenGVLab MAE pretraining checkpoint, UnlabeledHybrid-1M) + mean pooling, new
    LayerNorm and linear head, as in VideoMAE fine-tuning. The encoder is rebuilt here to match the checkpoint's
    state-dict keys (the repo's own code is not run); the MAE decoder, mask token and final `norm` are not used."""
    import json

    import torch
    import torch.nn.functional as Fn
    import torch.utils.checkpoint as cp
    from torch import nn
    from transformers.utils import cached_file

    c = json.load(open(cached_file(VMV2, "config.json")))["model_config"]
    d, heads, p, tub = c["embed_dim"], c["num_heads"], c["patch_size"], c["tubelet_size"]
    n_tok = (c["img_size"] // p) ** 2 * (c["num_frames"] // tub)
    assert not c["use_learnable_pos_emb"] and not c["cos_attn"] and not c["init_values"]

    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(d, 3 * d, bias=False)
            self.q_bias, self.v_bias = nn.Parameter(torch.zeros(d)), nn.Parameter(torch.zeros(d))
            self.proj = nn.Linear(d, d)

        def forward(self, x):
            B, N, _ = x.shape
            bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias), self.v_bias))
            q, k, v = Fn.linear(x, self.qkv.weight, bias).reshape(B, N, 3, heads, -1).permute(2, 0, 3, 1, 4)
            return self.proj(Fn.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, d))

    class Mlp(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1, self.act = nn.Linear(d, int(d * c["mlp_ratio"])), nn.GELU()
            self.fc2 = nn.Linear(int(d * c["mlp_ratio"]), d)

        def forward(self, x):
            return self.fc2(self.act(self.fc1(x)))

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1, self.attn = nn.LayerNorm(d, eps=c["layer_norm_eps"]), Attn()
            self.norm2, self.mlp = nn.LayerNorm(d, eps=c["layer_norm_eps"]), Mlp()

        def forward(self, x):
            x = x + self.attn(self.norm1(x))
            return x + self.mlp(self.norm2(x))

    class PatchEmbed(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Conv3d(3, d, (tub, p, p), (tub, p, p))

        def forward(self, x):  # B C T H W -> B N d
            return self.proj(x).flatten(2).transpose(1, 2)

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_embed = PatchEmbed()
            self.blocks = nn.ModuleList(Block() for _ in range(c["depth"]))
            pos = np.arange(n_tok)[:, None] / np.power(10000, 2 * (np.arange(d) // 2) / d)[None]
            pos[:, 0::2], pos[:, 1::2] = np.sin(pos[:, 0::2]), np.cos(pos[:, 1::2])
            self.register_buffer("pos_embed", torch.tensor(pos, dtype=torch.float32)[None], persistent=False)
            self.fc_norm, self.head = nn.LayerNorm(d, eps=1e-6), nn.Linear(d, n_out)

        def forward(self, x):  # x: B T C H W
            t = self.patch_embed(x.transpose(1, 2))
            t = t + self.pos_embed.to(t.dtype)
            for blk in self.blocks:
                t = cp.checkpoint(blk, t, use_reentrant=False) if grad_ckpt and self.training else blk(t)
            return self.head(self.fc_norm(t.mean(1)))

    m = Encoder()
    if load:
        from safetensors.torch import load_file

        sd = {k.removeprefix("model."): v for k, v in load_file(cached_file(VMV2, "model.safetensors")).items()}
        sd = {k: v for k, v in sd.items() if k.split(".")[0] in ("patch_embed", "blocks")}  # MAE decoder etc. dropped
        missing, unexpected = m.load_state_dict(sd, strict=False)
        assert not unexpected and set(missing) == {"fc_norm.weight", "fc_norm.bias", "head.weight", "head.bias"}, \
            (missing, unexpected)
    return m


def preprocessing(model):
    """(input side, mean, std) from the checkpoint's (video_)preprocessor_config.json, else config.json image_size and
    ImageNet statistics (local fold / adapted checkpoints carry config.json only)."""
    import json

    if model == V21:
        return 384, *IMAGENET
    from transformers.utils import cached_file

    def read(name):
        f = cached_file(model, name, _raise_exceptions_for_missing_entries=False)
        return json.load(open(f)) if f else {}

    c = read("video_preprocessor_config.json") or read("preprocessor_config.json")
    size = c.get("crop_size") or c.get("size") or {}
    side = size if isinstance(size, int) else size.get("height") or size.get("shortest_edge")
    side = side or read("config.json").get("image_size") or S
    return int(side), c.get("image_mean", IMAGENET[0]), c.get("image_std", IMAGENET[1])


def save_fold(ck, model, meta, preds):
    """Fold model + metadata + its predictions, written to a temp folder and renamed when complete."""
    import json
    import shutil

    import torch

    tmp = ck.with_name(ck.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    if hasattr(model, "save_pretrained"):
        model.save_pretrained(tmp)
    else:
        torch.save(model.state_dict(), tmp / "fusion.pt")
    np.savez(tmp / "preds.npz", **preds)
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    shutil.rmtree(ck, ignore_errors=True)
    tmp.rename(ck)


def all_clips():
    pub, priv = load_meta()
    tmpl = template()
    privi = priv.set_index("clip").reindex(tmpl["clip"]).dropna(how="all").reset_index()
    return pub, privi


def crop_clip(args):
    clip, boxes, scale = args
    cap = cv2.VideoCapture(str(clip_path(clip)))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    idx, M = window(len(frames), fps, boxes, *frames[0].shape[:2], scale)
    return np.stack([cv2.warpAffine(frames[i], M, (S, S), flags=cv2.INTER_AREA)[:, :, ::-1] for i in idx])


def window(n, fps, boxes, h, w, scale=SCALE):
    """Frame indices (last T frames at about 30 fps) and the affine map from the frame to the S x S crop."""
    if WINDOW:
        idx = [max(0, n - 1 - int(round(t * fps))) for t in np.linspace(WINDOW, 0, T)]
    else:
        stride = max(1, round(fps / 30))
        idx = [max(0, n - 1 - stride * i) for i in range(T)][::-1]
    if len(boxes):
        x1, y1, x2, y2 = boxes[:, 0].min() * w, boxes[:, 1].min() * h, boxes[:, 2].max() * w, boxes[:, 3].max() * h
        side = scale * float(((boxes[:, 3] - boxes[:, 1]) * h).max())
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    else:
        side, cx, cy = float(h), w / 2, h / 2
    side = max(side, 32.0)
    # Affine map from the square crop to S x S; pixels outside the frame become black.
    a = S / side
    return idx, np.array([[a, 0, S / 2 - a * cx], [0, a, S / 2 - a * cy]], np.float32)


# 18.2 #2: a resumed fold must come from the same recipe; these settings change what the fold model learns
RESUME_KEYS = ("lr", "gk_w", "llrd", "role", "model", "seed", "split_seed", "epochs", "bs", "flow", "fusion", "no_pose",
               "mid_aux", "grad_ckpt", "frames", "crops", "lp_epochs", "lp_lr", "accum", "actor_fusion", "ctx")


def resume_guard(ck, args, **extra):
    """Refuse to reuse a fold whose saved meta.json disagrees with this run (keys missing from old checkpoints are skipped)."""
    saved = json.loads((ck / "meta.json").read_text())
    now = json.loads(json.dumps(dict(vars(args), **extra), default=str))  # same serialisation as save_fold
    bad = [f"{k}: saved {saved[k]!r} vs now {now[k]!r}" for k in RESUME_KEYS if k in saved and saved[k] != now[k]]
    assert not bad, f"--resume: {ck} was trained with a different recipe:\n  " + "\n  ".join(bad)
    skipped = [k for k in RESUME_KEYS if k not in saved]
    if skipped:
        print(f"--resume: {ck.name} meta.json predates {skipped}; not checked", flush=True)


def crops_file(role):
    # under PK_OUTER=k: crops from that fold's role picks (tracks/raw_p20_o<k>.csv), training + outer-test clips only
    w = f"_w{int(round(WINDOW * 1000))}" if WINDOW else ""
    w += (f"_t{T}" if T != 16 else "") + (f"_s{SCALE:g}" if SCALE != 2.5 else "") + (f"_px{S}" if S != 224 else "")
    return (f"vft_crops{w}{OUTER_TAG}.npy" if role == "kicker" else f"vft_crops_{role}{w}{OUTER_TAG}.npy")


def prep(workers, role="kicker", scale=SCALE):
    assert scale == SCALE, "set PK_VFT_SCALE instead of --scale so the crop file name records the scale"
    pub, privi = all_clips()
    clips = list(pub["clip"]) + list(privi["clip"])
    tr = pd.read_csv(ROOT / "tracks" / f"raw_p20{OUTER_TAG}.csv").dropna(subset=["x1"])
    tr = tr[tr["role"] == role]
    boxes = {c: g[["x1", "y1", "x2", "y2"]].values for c, g in tr.groupby("clip")}
    jobs = [(c, boxes.get(c, np.zeros((0, 4))), scale) for c in clips]
    # Written to a temp file and renamed when complete, so an interrupted run never leaves a half-filled crop file (R7).
    dest = FEAT / crops_file(role)
    tmp = dest.with_name(f".{dest.name}.tmp.npy")
    arr = np.lib.format.open_memmap(tmp, "w+", np.uint8, (len(clips), T, S, S, 3))
    t0 = time.time()
    with Pool(workers) as pool:
        for i, x in enumerate(pool.imap(crop_clip, jobs, chunksize=4)):
            arr[i] = x
            if i % 200 == 0:
                print(f"{i}/{len(clips)} {time.time() - t0:.0f}s", flush=True)
    arr.flush()
    del arr
    os.replace(tmp, dest)
    cf = FEAT / f"vft_clips{OUTER_TAG}.npy"
    if cf.exists():  # same clip order for every crop file
        assert list(np.load(cf)) == clips, "clip order differs from vft_clips"
    else:
        np.save(cf, np.array(clips))
    print(f"wrote {len(clips)} crops; {sum(len(b) == 0 for _, b, _ in jobs)} clips without a {role} track")


POSE_F = 9  # sampled pose frames per clip (frames_from_end 16, 14, ..., 0 in raw_p20)
FLIP_KP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def pose_clip(args):
    """(POSE_F, 2, 17, 3) kicker / keeper keypoints in crop coordinates and (POSE_F,) seconds before the end."""
    import pickle

    clip, tr, h, w = args
    out, secs = np.zeros((POSE_F, 2, 17, 3), np.float32), np.zeros(POSE_F, np.float32)
    with open(FEAT / "raw_p20_vitpose" / f"{clip}.pkl", "rb") as f:
        rec = pickle.load(f)
    kb = tr[tr["role"] == "kicker"][["x1", "y1", "x2", "y2"]].values if len(tr) else np.zeros((0, 4))
    _, M = window(rec["n_frames"], rec["fps"], kb, h, w)
    back = list(rec["frames_from_end"])[-POSE_F:]
    persons = list(rec["persons"])[-POSE_F:]
    off = POSE_F - len(back)  # short clips: missing early frames stay zero (confidence 0)
    for f, (b, p) in enumerate(zip(back, persons)):
        secs[off + f] = b / rec["fps"]
        for r, role in enumerate(("kicker", "keeper")):
            row = tr[(tr["role"] == role) & (tr["frames_from_end"] == b)]
            if not len(row) or not len(p["boxes"]):
                continue
            iou = _iou(row[["x1", "y1", "x2", "y2"]].values[0], p["boxes"])
            if iou.max() < 0.9:
                continue
            k = p["kpts"][iou.argmax()].astype(np.float32)
            px, py = k[:, 0] * w, k[:, 1] * h
            cx, cy = M[0, 0] * px + M[0, 2], M[1, 1] * py + M[1, 2]  # crop pixels
            ok = k[:, 2] > 0.1
            out[off + f, r, :, 0] = np.where(ok, np.clip(2 * cx / S - 1, -3, 3), 0)
            out[off + f, r, :, 1] = np.where(ok, np.clip(2 * cy / S - 1, -3, 3), 0)
            out[off + f, r, :, 2] = np.where(ok, k[:, 2], 0)
    return out, secs


def _iou(a, b):
    x1, y1 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    x2, y2 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter + 1e-9)


def prep_pose(workers):
    pub, privi = all_clips()
    clips = list(np.load(FEAT / f"vft_clips{OUTER_TAG}.npy"))
    meta = pd.concat([pub, privi]).set_index("clip")
    tr = pd.read_csv(ROOT / "tracks" / f"raw_p20{OUTER_TAG}.csv").dropna(subset=["x1"])
    groups = {c: g for c, g in tr.groupby("clip")}
    jobs = [(c, groups.get(c, tr.iloc[:0]), meta.loc[c, "height"], meta.loc[c, "width"]) for c in clips]
    with Pool(workers) as pool:
        res = pool.map(pose_clip, jobs, chunksize=8)
    pose, secs = np.stack([r[0] for r in res]), np.stack([r[1] for r in res])
    for name, arr in (("vft_pose", pose), ("vft_pose_t", secs)):
        tmp = FEAT / f".{name}{OUTER_TAG}.npy.tmp"
        with open(tmp, "wb") as f:
            np.save(f, arr)
        tmp.rename(FEAT / f"{name}{OUTER_TAG}.npy")
    have = pose[..., 2].sum(-1) > 0  # (clips, F, role)
    print(f"wrote vft_pose{OUTER_TAG}.npy {pose.shape}; frames with kicker pose {have[..., 0].mean():.3f}, "
          f"keeper {have[..., 1].mean():.3f}; clips with no kicker pose {(~have[..., 0].any(1)).sum()}")


def fusion_model(base, use_pose, n_out):
    import torch
    from torch import nn
    from transformers import VideoMAEForVideoClassification

    class Fusion(nn.Module):
        def __init__(self):
            super().__init__()
            cls = VideoMAEForVideoClassification.from_pretrained(base)
            self.backbone, self.norm = cls.videomae, cls.fc_norm
            d = cls.config.hidden_size
            self.use_pose = use_pose
            self.kv = nn.Linear(d, 256)
            self.pose_in = nn.Sequential(nn.Linear(17 * 3 + 2, 256), nn.GELU(), nn.Linear(256, 256))
            self.attn = nn.MultiheadAttention(256, 4, batch_first=True)
            self.ln = nn.LayerNorm(256)
            self.head = nn.Linear(d + 256 + 1, n_out)

        def forward(self, x, pose, secs, foot):
            h = self.backbone(pixel_values=x).last_hidden_state  # B N d
            pooled = self.norm(h.mean(1)) if self.norm is not None else h[:, 0]
            B = len(x)
            if self.use_pose:
                F_ = pose.shape[1]
                tok = torch.cat([pose.flatten(3),  # B F 2 51
                                 secs.view(B, F_, 1, 1).expand(B, F_, 2, 1),
                                 torch.tensor([-1.0, 1.0], device=x.device).view(1, 1, 2, 1).expand(B, F_, 2, 1)], -1)
                tok = tok.flatten(1, 2)  # B 2F 53
                m = (pose[..., 2].sum(-1) > 0).flatten(1).float()  # B 2F: token has a pose
                q = self.pose_in(tok)
                kv = self.kv(h)
                a, _ = self.attn(q, kv, kv, need_weights=False)
                a = self.ln(a + q)
                att = (a * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
            else:
                att = pooled.new_zeros(B, 256)
            return self.head(torch.cat([pooled, att.to(pooled.dtype), foot.view(-1, 1).to(pooled.dtype)], 1))

    return Fusion()


def actor_model(base, n_out, grad_ckpt=False, load=True):
    """18.4 #4 synchronous actor fusion: the V-JEPA 2 encoder runs the kicker's and the keeper's T frames as two clips
    (shared weights, same time positions), each actor's patch tokens get a learned actor embedding (zero at start), and
    the checkpoint's attentive pooler + a new linear head read the tokens of both actors together. The two-stream
    control (--role both) instead encodes one 2T-frame clip, kicker frames first."""
    import torch
    from torch import nn
    from transformers import AutoConfig, VJEPA2ForVideoClassification

    class ActorFusion(nn.Module):
        def __init__(self):
            super().__init__()
            if load:
                self.cls = VJEPA2ForVideoClassification.from_pretrained(base, num_labels=n_out, ignore_mismatched_sizes=True)
            else:  # --reload: structure only, weights come from fusion.pt
                self.cls = VJEPA2ForVideoClassification(AutoConfig.from_pretrained(base, num_labels=n_out))
            self.actor = nn.Parameter(torch.zeros(2, self.cls.config.hidden_size))
            if grad_ckpt:
                self.cls.gradient_checkpointing_enable()

        def forward(self, x):  # x: B 2T C H W, kicker frames then keeper frames
            B, T2 = x.shape[:2]
            h = self.cls.vjepa2(pixel_values_videos=x.reshape(B * 2, T2 // 2, *x.shape[2:]), skip_predictor=True)
            h = h.last_hidden_state.view(B, 2, -1, self.cls.config.hidden_size)  # B actor N d
            h = (h + self.actor.view(1, 2, 1, -1).to(h.dtype)).flatten(1, 2)
            return self.cls.classifier(self.cls.pooler(h))

    return ActorFusion()


def train(args):
    import torch
    import torch.nn.functional as Fn
    from transformers import VideoMAEForVideoClassification, VJEPA2ForVideoClassification

    torch.manual_seed(args.seed)
    dev = "cuda"
    pub, privi = all_clips()
    clips = list(np.load(FEAT / f"vft_clips{OUTER_TAG}.npy"))
    pos = {c: i for i, c in enumerate(clips)}
    print("loading crops into memory", flush=True)
    if args.role == "both":  # two-stream: the kicker's T frames, then the keeper's T frames, as one 2T-frame clip
        crops = np.concatenate([np.load(FEAT / crops_file(r), mmap_mode="r") for r in ("kicker", "keeper")], axis=1)
    elif args.ctx:  # 18.4 #5: the context crops' frames, then the late kicker crops' T frames, as one clip
        crops = np.concatenate([np.load(FEAT / f, mmap_mode="r") for f in (args.ctx, crops_file("kicker"))], axis=1)
    else:
        crops = np.ascontiguousarray(np.load(FEAT / ("vft_flow.npy" if args.flow else crops_file(args.role)), mmap_mode="r"))
    nT = crops.shape[1] if args.role == "both" or args.ctx else T  # frames per model input
    src_files = ["vft_flow.npy"] if args.flow else [args.ctx, crops_file("kicker")] if args.ctx else \
        [crops_file(r) for r in (("kicker", "keeper") if args.role == "both" else (args.role,))]
    cs = crops.shape[2]  # crop side: S, or 256 for the X7 lower-body crops (prep_lowbody.py)
    if args.fusion:
        pose_all = torch.from_numpy(np.load(FEAT / f"vft_pose{OUTER_TAG}.npy")).to(dev)
        secs_all = torch.from_numpy(np.load(FEAT / f"vft_pose_t{OUTER_TAG}.npy")).to(dev)
        foot_all = torch.zeros(len(clips), device=dev)
        rf = pd.concat([pub, privi]).set_index("clip")["right_foot"]
        foot_all[:] = torch.tensor([2.0 * rf[c] - 1 for c in clips], device=dev)
        flip_kp = torch.tensor(FLIP_KP, device=dev)
    yk = pub["kick_direction"].map({c: i for i, c in enumerate(KICK)}).values
    yg = pub["goalkeeper_direction"].map({c: i for i, c in enumerate(GK)}).values
    pi = np.array([pos[c] for c in pub["clip"]])
    qi = np.array([pos[c] for c in privi["clip"]])
    side, m_, s_ = preprocessing(args.model.format(fold=0))
    print(f"input {side} px (crops {cs} px), mean {m_}, std {s_}", flush=True)
    mean = torch.tensor(m_, device=dev).view(1, 1, 3, 1, 1) * 255
    std = torch.tensor(s_, device=dev).view(1, 1, 3, 1, 1) * 255

    # --tta views read their frames from view_src[:, off:off + T] and keep the centre `zoom` of the crop; the default
    # view is the training input (crops, off 0, zoom 1). Rebound per view in the reload loop below.
    view_src, off, zoom = crops, 0, 1.0
    if args.tta:
        assert args.role == "kicker" and T == 16 and SCALE == 2.5 and not (args.flow or args.fusion)
        # The crop square depends on all track boxes, not on T, so the last 16 of the 32-frame crops are the base crops.
        tta_src = {2.5: crops, "t32": np.ascontiguousarray(np.load(FEAT / f"vft_crops_t32{OUTER_TAG}.npy", mmap_mode="r")),
                   4.0: np.ascontiguousarray(np.load(FEAT / f"vft_crops_s4{OUTER_TAG}.npy", mmap_mode="r"))}
        assert np.array_equal(tta_src["t32"][:8, 16:], crops[:8]), "32-frame crops do not extend the base crops"

    def batch(ix, flip=None, aug=False):
        x = torch.from_numpy(view_src[ix][:, off:off + nT]).to(dev).permute(0, 1, 4, 2, 3).float()  # B T C H W
        if zoom < 1.0:
            m = int(round(cs * (1 - zoom) / 2))
            x = x[..., m:cs - m, m:cs - m]
        if args.flow:  # (dx, dy) -> (dx, dy, magnitude), in crop pixels / 10
            x = x * (FLOW_CLIP / 127 / 10)
            x = torch.cat([x, x.norm(dim=2, keepdim=True)], 2)
        s = t = None
        if aug:  # random zoom 0.85-1 and shift, same for all frames of a clip
            B = len(ix)
            s = torch.empty(B, device=dev).uniform_(0.85, 1.0)
            t = torch.empty(B, 2, device=dev).uniform_(-0.08, 0.08)
            theta = torch.zeros(B, 2, 3, device=dev)
            theta[:, 0, 0], theta[:, 1, 1], theta[:, :, 2] = s, s, t
            grid = Fn.affine_grid(theta, (B, 3, cs, cs), align_corners=False)
            x = torch.stack([Fn.grid_sample(x[:, j], grid, align_corners=False) for j in range(nT)], 1)
        if flip is not None:
            x = torch.where(flip.view(-1, 1, 1, 1, 1), x.flip(-1), x)
            if args.flow:  # a mirrored flow field also points the other way horizontally
                x[:, :, 0] = torch.where(flip.view(-1, 1, 1, 1), -x[:, :, 0], x[:, :, 0])
        if x.shape[-1] != side:  # e.g. V-JEPA 2 at 256 px (R8), or a --tta zoom view
            B_ = x.shape[0]
            x = Fn.interpolate(x.flatten(0, 1), size=(side, side), mode="bilinear", align_corners=False)
            x = x.view(B_, nT, -1, side, side)
        x = x if args.flow else (x - mean) / std
        if not args.fusion:
            return x
        it = torch.as_tensor(ix, device=dev)
        p, ft = pose_all[it].clone(), foot_all[it]  # p: B F 2 17 3
        have = p[..., 2] > 0
        if aug:  # the crop point u samples the frame at s * u + t, so a keypoint at q moves to (q - t) / s
            for d in (0, 1):
                p[..., d] = torch.where(have, (p[..., d] - t[:, d].view(-1, 1, 1, 1)) / s.view(-1, 1, 1, 1), 0)
        if flip is not None:
            pf = p[:, :, :, flip_kp]
            pf[..., 0] = -pf[..., 0]
            p = torch.where(flip.view(-1, 1, 1, 1, 1), pf, p)
            ft = torch.where(flip, -ft, ft)
        return x, p, secs_all[it], ft

    v21 = args.model == V21
    vmv2 = args.model == VMV2
    actor = args.actor_fusion
    custom = v21 or vmv2 or actor  # not a transformers classifier: state dict in fusion.pt, own head
    vjepa = "vjepa2" in args.model.lower() and not v21

    def fwd(model, x):
        if args.fusion:
            return model(*x).float()
        if custom:
            return model(x).float()
        return (model(pixel_values_videos=x) if vjepa else model(pixel_values=x)).logits.float()

    def predict(model, ix):
        if not len(ix):  # --full: no validation clips
            return np.zeros((0, 3)), np.zeros((0, 3))
        model.eval()
        pk, pg = [], []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for k in range(0, len(ix), args.pred_bs):
                b = ix[k:k + args.pred_bs]
                lo = fwd(model, batch(b))
                lf = fwd(model, batch(b, torch.ones(len(b), dtype=torch.bool, device=dev)))
                pk.append(((lo[:, :3].softmax(1) + lf[:, :3].softmax(1)[:, SWAP]) / 2).cpu().numpy())
                pg.append(((lo[:, 3:6].softmax(1) + lf[:, 3:6].softmax(1)[:, SWAP]) / 2).cpu().numpy())
        return np.concatenate(pk), np.concatenate(pg)

    def write_member(name, ok, og, tk, tg):
        for d, cl, pk_, pg_ in (("oof", pub["clip"], ok, og), ("preds", privi["clip"], tk, tg)):
            if args.full and d == "oof":
                continue
            df = pd.DataFrame({"clip": cl.values})
            for j, c in enumerate(KICK):
                df[f"kick_direction={c}"] = pk_[:, j]
            for j, c in enumerate(GK):
                df[f"goalkeeper_direction={c}"] = pg_[:, j]
            save_member(df, d, f"{name}__videomae")
        print(f"wrote oof/ and preds/{name}__videomae.csv")

    oof_k, oof_g = np.zeros((len(pub), 3)), np.zeros((len(pub), 3))
    test_k, test_g = np.zeros((len(privi), 3)), np.zeros((len(privi), 3))
    tta_p, tta_q = np.zeros((len(TTA_VIEWS), 2, len(pub), 3)), np.zeros((len(TTA_VIEWS), 2, len(privi), 3))
    # nested: the persisted inner folds (the same for every seed); otherwise GroupKFold(5) shuffled by the seed
    splits = folds(pub, args.seed if args.split_seed is None else args.split_seed)
    if args.full:
        splits = [(np.arange(len(pub)), np.arange(0))]
    elif args.train_frac < 1:  # drop whole sources, so the kept clips stay source-grouped
        rng_ = np.random.default_rng(1000 + args.seed)
        src_ = pub["source_id"].values
        for i_, (a, b) in enumerate(splits):
            u_ = np.unique(src_[a])
            keep = rng_.choice(u_, int(round(args.train_frac * len(u_))), replace=False)
            splits[i_] = (a[np.isin(src_[a], keep)], b)
            print(f"fold {i_}: train-frac {args.train_frac}: {len(splits[i_][0])} of {len(a)} clips", flush=True)
    swap = torch.tensor(SWAP, device=dev)
    srcid = pd.factorize(pub["source_id"])[0]  # --supcon: positives must come from another source
    worst = 0.0
    for fold, (a, b) in enumerate(splits):
        t0 = time.time()
        ck = CKPT / f"{args.name}{OUTER_TAG}" / f"fold{fold}"
        if args.reload:
            if args.fusion or custom:
                model = (v21_model(6, load=False) if v21 else vmv2_model(6, load=False) if vmv2 else
                         actor_model(args.model.format(fold=fold), 6, load=False) if actor else
                         fusion_model(args.model.format(fold=fold), not args.no_pose, 6 + (args.mid_aux > 0))).to(dev)
                model.load_state_dict(torch.load(ck / "fusion.pt", map_location=dev))
            else:
                model = (VJEPA2ForVideoClassification if vjepa else VideoMAEForVideoClassification).from_pretrained(
                    ck).to(dev)
            ref = np.load(ck / "preds.npz", allow_pickle=True)  # our own files; early checkpoints stored object ids
            assert list(ref["val_clips"]) == list(pub["clip"].values[b]), f"fold {fold}: split differs from checkpoint"
            for v, (sh, sc) in enumerate(TTA_VIEWS if args.tta else [(0, 2.5)]):
                if args.tta:  # shift: window ends sh sampled frames earlier; sc: crop side / kicker height
                    view_src, off = (tta_src["t32"], 16 - sh) if sh else (tta_src[2.5 if sc <= 2.5 else 4.0], 0)
                    zoom = sc / (2.5 if sc <= 2.5 else 4.0)
                got = predict(model, pi[b]) + predict(model, qi)
                if args.tta:
                    tta_p[v, 0][b], tta_p[v, 1][b] = got[0], got[1]
                    tta_q[v, 0] += got[2] / len(splits)
                    tta_q[v, 1] += got[3] / len(splits)
                    print(f"fold {fold} view shift {sh} scale {sc}: kick {(got[0].argmax(1) == yk[b]).mean():.4f} "
                          f"{time.time() - t0:.0f}s", flush=True)
                if (sh, sc) == (0, 2.5):  # the training view must still reproduce the stored predictions
                    d = max(float(np.abs(g - ref[k]).max(initial=0.0)) for g, k in zip(got, ("val_k", "val_g", "test_k", "test_g")))
                    worst = max(worst, d)
            view_src, off, zoom = crops, 0, 1.0
            print(f"fold {fold} reloaded {ck}: max |p - stored| {d:.2e} {time.time() - t0:.0f}s", flush=True)
            del model
            torch.cuda.empty_cache()
            continue
        if args.fold is not None and fold != args.fold:  # --fold: this job trains one fold only
            continue
        if args.resume and (ck / "preds.npz").exists():  # fold finished by an earlier (timed-out) run of this name
            resume_guard(ck, args, frames=nT, crops=src_files)
            ref = np.load(ck / "preds.npz", allow_pickle=True)
            assert list(ref["val_clips"]) == list(pub["clip"].values[b]), f"fold {fold}: split differs from checkpoint"
            assert list(ref["test_clips"]) == list(privi["clip"]), f"fold {fold}: test clips differ from checkpoint"
            oof_k[b], oof_g[b] = ref["val_k"], ref["val_g"]
            test_k += ref["test_k"] / len(splits)
            test_g += ref["test_g"] / len(splits)
            print(f"fold {fold} resumed from {ck}: val kick {(ref['val_k'].argmax(1) == yk[b]).mean():.4f}", flush=True)
            continue
        if args.fusion:  # new layers (attention, pose MLP, head) at 10x the backbone lr, in fusion and control alike
            model = fusion_model(args.model.format(fold=fold), not args.no_pose, 6 + (args.mid_aux > 0)).to(dev)
            new = [p_ for n_, p_ in model.named_parameters() if not n_.startswith("backbone.")]
            old = [p_ for n_, p_ in model.named_parameters() if n_.startswith("backbone.")]
            groups, lrs = [{"params": old}, {"params": new}], [args.lr, 10 * args.lr]
        elif custom:  # pretrained encoder at lr, new head at 10x
            if actor:  # 18.4 #4: checkpoint encoder, pooler and (resized) head at lr like the two-stream control; actor embedding at 10x
                model = actor_model(args.model.format(fold=fold), 6, grad_ckpt=args.grad_ckpt).to(dev)
            else:
                model = (v21_model if v21 else vmv2_model)(6, grad_ckpt=args.grad_ckpt).to(dev)
            heads_ = ("fc_norm", "head")
            is_new = ((lambda n_: n_ == "actor") if actor else (lambda n_: not n_.startswith("backbone.")) if v21 else
                      (lambda n_: n_.split(".")[0] in heads_))
            new = [p_ for n_, p_ in model.named_parameters() if is_new(n_)]
            old = [p_ for n_, p_ in model.named_parameters() if not is_new(n_)]
            groups, lrs = [{"params": old}, {"params": new}], [args.lr, 10 * args.lr]
        else:
            model = (VJEPA2ForVideoClassification if vjepa else VideoMAEForVideoClassification).from_pretrained(
                args.model.format(fold=fold), num_labels=6 + (args.mid_aux > 0), ignore_mismatched_sizes=True).to(dev)
            groups, lrs = [{"params": list(model.parameters())}], [args.lr]
            if args.llrd < 1:  # X15: encoder layer i of L at lr * d^(L - i), patch embedding at lr * d^(L + 1); top at lr
                assert vjepa, "--llrd is written for the V-JEPA 2 encoder"
                L_ = model.config.num_hidden_layers

                def depth(n_):
                    if n_.startswith("vjepa2.encoder.layer."):
                        return L_ - int(n_.split(".")[3])
                    return L_ + 1 if n_.startswith("vjepa2.encoder.embeddings.") else 0

                by = {}
                for n_, p_ in model.named_parameters():
                    by.setdefault(depth(n_), []).append(p_)
                groups = [{"params": by[k]} for k in sorted(by)]
                lrs = [args.lr * args.llrd ** k for k in sorted(by)]
        if args.grad_ckpt and not custom:  # custom: set in v21_model / vmv2_model
            model.gradient_checkpointing_enable()
        # 19.4 A: class-balanced supervised contrastive loss (Khosla 2020; BCL, Zhu 2022) on the pooled features that feed
        # the classifier, through its own projection head at 10x lr. Positives share the (mirrored) kick label and come
        # from another source; the denominator averages exp(sim) within each class before summing over classes, so the
        # rare middle class counts as much as left / right. A FIFO bank of detached embeddings widens the 4-clip micro-batch.
        proj, feat = None, {}
        if args.supcon > 0:
            assert vjepa and not custom and not args.fusion and not args.lp_epochs, "--supcon is written for the V-JEPA 2 HF model"
            h_ = model.config.hidden_size
            proj = torch.nn.Sequential(torch.nn.Linear(h_, h_), torch.nn.ReLU(), torch.nn.Linear(h_, 128)).to(dev)
            groups, lrs = groups + [{"params": list(proj.parameters())}], lrs + [10 * args.lr]
            model.classifier.register_forward_pre_hook(lambda m_, x_: feat.__setitem__("z", x_[0]))
            bank = dict(z=torch.zeros(0, 128, device=dev), y=torch.zeros(0, dtype=torch.long, device=dev),
                        s=torch.zeros(0, dtype=torch.long, device=dev))

            def supcon(ix_, y_):
                z = Fn.normalize(proj(feat["z"].float()), dim=1)
                s_ = torch.as_tensor(srcid[ix_], device=dev)
                kz, ky, ks = torch.cat([z, bank["z"]]), torch.cat([y_, bank["y"]]), torch.cat([s_, bank["s"]])
                sim = z @ kz.T / args.supcon_tau
                self_ = torch.zeros_like(sim, dtype=torch.bool)
                self_[:, :len(z)] = torch.eye(len(z), dtype=torch.bool, device=dev)
                cls = Fn.one_hot(ky, 3).float()
                den = ((sim.exp().masked_fill(self_, 0) @ cls) / ((~self_).float() @ cls).clamp(min=1)).sum(1)
                pos = (y_[:, None] == ky[None]) & (s_[:, None] != ks[None]) & ~self_
                ok = pos.any(1)
                bank.update(z=torch.cat([z.detach(), bank["z"]])[:args.supcon_bank],
                            y=torch.cat([y_, bank["y"]])[:args.supcon_bank], s=torch.cat([s_, bank["s"]])[:args.supcon_bank])
                if not ok.any():
                    return sim.sum() * 0
                return (-((sim - den.log()[:, None]) * pos).sum(1)[ok] / pos.sum(1)[ok]).mean()
        tk, tg = torch.tensor(yk, device=dev), torch.tensor(yg, device=dev)
        # 18.4 #2 LP-FT: with --lp-epochs N, the first N epochs train only the new layers on a frozen encoder (own
        # one-cycle at --lp-lr), then the remaining epochs fine-tune everything as usual. Same total epochs as the control.
        phases = ((0, args.lp_epochs, True), (args.lp_epochs, args.epochs, False)) if args.lp_epochs else ((0, args.epochs, False),)
        # --epoch-ckpt (preemptible nodes): after every epoch but the last, model / optimizer / scheduler / RNG state and the
        # phase go to fold<k>.ep; --resume continues the fold after that epoch. Removed once the fold itself is saved.
        epk, start = ck.with_name(ck.name + ".ep"), 0
        if args.resume and (epk / "state.pt").exists():
            resume_guard(epk, args, frames=nT, crops=src_files)
            st = torch.load(epk / "state.pt", map_location=dev, weights_only=False)
            model.load_state_dict(st["model"])
            if proj is not None:
                proj.load_state_dict(st["proj"])
            torch.set_rng_state(st["rng"])
            torch.cuda.set_rng_state(st["cuda_rng"])
            start = st["epoch"] + 1
            print(f"fold {fold} resumed after epoch {st['epoch']} (phase {st['phase']}) from {epk}", flush=True)
        for ph, (e0, e1, lp) in enumerate(phases):
            if e1 <= start:  # phase finished before the checkpoint
                continue
            if args.lp_epochs:
                assert vjepa and not custom and not args.fusion, "--lp-epochs is written for the V-JEPA 2 HF model"
                for n_, p_ in model.named_parameters():
                    if n_.startswith("vjepa2."):
                        p_.requires_grad_(not lp)
            g_, l_ = ([{"params": [p_ for p_ in model.parameters() if p_.requires_grad]}], [args.lp_lr]) if lp else (groups, lrs)
            opt = torch.optim.AdamW(g_, lr=l_[0], weight_decay=0.05)
            steps = (e1 - e0) * (len(a) // args.bs)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, l_, total_steps=steps, pct_start=0.1)
            if start > e0:  # checkpoint taken inside this phase
                assert st["phase"] == ph, f"fold {fold}: checkpoint phase {st['phase']} vs {ph}"
                opt.load_state_dict(st["opt"])
                sched.load_state_dict(st["sched"])
            for ep in range(max(e0, start), e1):
                model.train()
                perm, tot = np.random.default_rng(args.seed * 100 + fold * 10 + ep).permutation(a), 0.0
                for k in range(0, len(perm) - args.bs + 1, args.bs):
                    b_ = perm[k:k + args.bs]
                    fl = torch.rand(len(b_), device=dev) < 0.5
                    opt.zero_grad(set_to_none=True)
                    m_ = len(b_) // args.accum  # --accum: same batch in accum micro-batches, one optimizer step
                    for j_ in range(args.accum):
                        c_ = slice(j_ * m_, (j_ + 1) * m_)
                        lk, lg = tk[b_[c_]], tg[b_[c_]]
                        lk, lg = torch.where(fl[c_], swap[lk], lk), torch.where(fl[c_], swap[lg], lg)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            out = fwd(model, batch(pi[b_[c_]], fl[c_], aug=True))
                        loss = Fn.cross_entropy(out[:, :3], lk, label_smoothing=0.1) + \
                            args.gk_w * Fn.cross_entropy(out[:, 3:6], lg, label_smoothing=0.1)
                        if args.mid_aux > 0:  # middle vs side (mirror-invariant target)
                            loss = loss + args.mid_aux * Fn.binary_cross_entropy_with_logits(out[:, 6], (lk == 1).float())
                        if proj is not None:
                            loss = loss + args.supcon * supcon(b_[c_], lk)
                        (loss / args.accum).backward()
                        tot += loss.item() / args.accum
                    torch.nn.utils.clip_grad_norm_(list(model.parameters()) + (list(proj.parameters()) if proj else []), 1.0)
                    opt.step()
                    sched.step()
                pk_, pg_ = predict(model, pi[b])
                print(f"fold {fold} epoch {ep} loss {tot / (len(perm) // args.bs):.3f} val kick "
                      f"{(pk_.argmax(1) == yk[b]).mean() if len(b) else float('nan'):.4f} "
                      f"gk {(pg_.argmax(1) == yg[b]).mean() if len(b) else float('nan'):.4f} "
                      f"{time.time() - t0:.0f}s", flush=True)
                if args.epoch_ckpt and ep < args.epochs - 1:
                    import shutil

                    tmp = epk.with_name(epk.name + ".tmp")
                    shutil.rmtree(tmp, ignore_errors=True)
                    tmp.mkdir(parents=True)
                    torch.save(dict(model=model.state_dict(), proj=proj.state_dict() if proj else None,
                                    opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep,
                                    phase=ph, rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()),
                               tmp / "state.pt")
                    (tmp / "meta.json").write_text(json.dumps(dict(vars(args), fold=fold, frames=nT, crops=src_files),
                                                              indent=1, default=str))
                    shutil.rmtree(epk, ignore_errors=True)
                    tmp.rename(epk)
        oof_k[b], oof_g[b] = pk_, pg_
        q = predict(model, qi)
        test_k += q[0] / len(splits)
        test_g += q[1] / len(splits)
        if args.ckpt:
            import transformers

            meta = dict(vars(args), fold=fold, split_seed_used=args.seed if args.split_seed is None else args.split_seed,
                        model_source=args.model.format(fold=fold), n_train=len(a), input_side=side, frames=nT, crops=src_files,
                        torch=torch.__version__, transformers=transformers.__version__)
            save_fold(ck, model, meta, dict(val_clips=np.array(list(pub["clip"].values[b]), dtype="U"), val_k=pk_, val_g=pg_,
                                            test_clips=np.array(list(privi["clip"]), dtype="U"), test_k=q[0], test_g=q[1]))
        if epk.exists():
            import shutil

            shutil.rmtree(epk)
        del model, opt
        torch.cuda.empty_cache()
    if args.fold is not None:
        print(f"fold {args.fold} done; run --resume without --fold to assemble the member", flush=True)
        return
    if args.reload:
        print(f"reload check: max |p - stored| over all folds {worst:.2e} (tolerance {args.tol:g})")
        if worst > args.tol:
            sys.exit(1)
        if args.tta:
            np.savez(FEAT / f"tta_{args.name}{OUTER_TAG}.npz", views=np.array(TTA_VIEWS), oof=tta_p, preds=tta_q)
            for tag, vs in TTA_SETS.items():
                ok, og = tta_p[vs, 0].mean(0), tta_p[vs, 1].mean(0)
                print(f"{tag} views {[TTA_VIEWS[v] for v in vs]}: OOF kick {(ok.argmax(1) == yk).mean():.4f} "
                      f"gk {(og.argmax(1) == yg).mean():.4f}", flush=True)
                write_member(f"{args.name}_{tag}", ok, og, tta_q[vs, 0].mean(0), tta_q[vs, 1].mean(0))
        return
    if not args.full:
        print(f"OOF kick {(oof_k.argmax(1) == yk).mean():.4f} gk {(oof_g.argmax(1) == yg).mean():.4f} "
              f"(gate: kick >= 0.70 alone)", flush=True)
    print(f"model {args.model} split {args.split_seed} epochs {args.epochs} lr {args.lr} seed {args.seed} fusion {args.fusion} "
          f"pose {args.fusion and not args.no_pose} mid_aux {args.mid_aux}")
    write_member(args.name, oof_k, oof_g, test_k, test_g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--name", default="vft_p20")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=1, help="split each --bs batch into this many micro-batches (less memory)")
    ap.add_argument("--pred-bs", type=int, default=32, help="clips per eval/predict forward (lower it on 40 GB GPUs)")
    ap.add_argument("--epoch-ckpt", action="store_true", help="save fold state after each epoch; --resume continues from it")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--gk-w", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=MODEL, help="may contain {fold} for a per-fold checkpoint (E5b)")
    ap.add_argument("--split-seed", type=int, default=None, help="fold split seed (default: --seed)")
    ap.add_argument("--flow", action="store_true", help="train on features/vft_flow.npy (scripts/extract_vflow.py)")
    ap.add_argument("--role", default="kicker", choices=["kicker", "keeper", "lowbody", "both"],
                    help="whose track the crop window follows; lowbody = X7 crops from prep_lowbody.py (train only); "
                         "both = kicker then keeper crops as one clip (two-stream, train only)")
    ap.add_argument("--scale", type=float, default=SCALE, help="crop side in units of the tallest box height")
    ap.add_argument("--prep-pose", action="store_true", help="write features/vft_pose.npy (E1)")
    ap.add_argument("--fusion", action="store_true", help="E1: VideoMAE + pose cross-attention + foot")
    ap.add_argument("--no-pose", action="store_true", help="with --fusion: identical model without the pose branch")
    ap.add_argument("--mid-aux", type=float, default=0.0, help="weight of the middle-vs-side auxiliary loss")
    ap.add_argument("--supcon", type=float, default=0.0, help="19.4 A: weight of the class-balanced SupCon loss")
    ap.add_argument("--supcon-tau", type=float, default=0.1)
    ap.add_argument("--supcon-bank", type=int, default=256, help="FIFO memory bank size for --supcon")
    ap.add_argument("--no-ckpt", action="store_true", help="R8: do not save the fold models (saved by default)")
    ap.add_argument("--reload", action="store_true", help="R8: re-predict from saved fold checkpoints and compare")
    ap.add_argument("--resume", action="store_true", help="with --train, reuse folds whose checkpoint preds.npz exists")
    ap.add_argument("--fold", type=int, default=None,
                    help="with --train: train only this fold (short jobs); assemble later with --resume")
    ap.add_argument("--full", action="store_true",
                    help="sec. 19: one model on all public clips; writes preds/ only (OOF partner = the CV run)")
    ap.add_argument("--train-frac", type=float, default=1.0,
                    help="sec. 19 learning curve: keep this fraction of each fold's training sources")
    ap.add_argument("--tta", action="store_true", help="X11: with --reload, also predict the TTA_VIEWS and write members")
    ap.add_argument("--tol", type=float, default=2e-3, help="--reload: max allowed probability difference")
    ap.add_argument("--lp-epochs", type=int, default=0, help="18.4 #2 LP-FT: head-only epochs on a frozen encoder first")
    ap.add_argument("--lp-lr", type=float, default=3e-4, help="peak lr of the LP-FT head-only phase")
    ap.add_argument("--llrd", type=float, default=1.0, help="X15: layer-wise lr decay per encoder layer (V-JEPA 2)")
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (X3: V-JEPA 2 ViT-g at 384 px)")
    ap.add_argument("--actor-fusion", action="store_true",
                    help="18.4 #4, with --role both: kicker and keeper clips through one shared V-JEPA 2 encoder, pooled together")
    ap.add_argument("--ctx", default=None,
                    help="18.4 #5: context crop file in features/ (e.g. vft_crops_w1500_s4_fix.npy, from --prep with "
                         "PK_VFT_WINDOW / PK_VFT_SCALE) put before the late kicker crops as one clip (kicker only)")
    args = ap.parse_args()
    if args.ctx and (args.role != "kicker" or args.flow or args.fusion or args.tta or args.actor_fusion):
        ap.error("--ctx needs --role kicker, without --flow / --fusion / --tta / --actor-fusion")
    if args.actor_fusion and not (args.role == "both" and "vjepa2" in args.model.lower() and args.model != V21
                                  and args.llrd == 1 and not (args.fusion or args.flow or args.lp_epochs or args.mid_aux)):
        ap.error("--actor-fusion needs --role both and a V-JEPA 2 HF model, without --llrd / --fusion / --flow / --lp-epochs / --mid-aux")
    args.ckpt = args.train and not args.no_ckpt
    assert args.fold is None or (args.train and args.ckpt and not args.reload), "--fold needs --train with checkpoints"
    if args.prep_pose:
        prep_pose(args.workers)
    if args.prep and args.role in ("lowbody", "both"):
        ap.error("lowbody crops come from scripts/prep_lowbody.py; both = prep kicker and keeper separately")
    if args.prep:
        prep(args.workers, args.role, args.scale)
    if args.tta and not args.reload:
        ap.error("--tta needs --reload")
    if args.train or args.reload:
        train(args)


if __name__ == "__main__":
    main()
