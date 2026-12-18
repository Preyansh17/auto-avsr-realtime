"""Phone-pipeline crops (.npz from devcrop.py) and the semg3-delivery training augmentations.

A devcrop clip holds gray96 (T,96,96) in 0..255; the model input is the centre (eval) or random (train) 88 crop,
/255, normalised (x-.421)/.165 -- exactly the phone's normalize_crop. Missing phone frames are stored as .421*255
so they normalise to 0, as on the phone.

Training augmentation order (all randomness from one random.Random = aug_rng, so it is seeded and resumable):
  speed (frame resampling) -> boundary truncation -> smooth affine shake on the 96 box -> photometric ->
  random 88 crop -> AdaptiveTimeMask(10, 25) (frames set to black) -> normalise.
"""
import math
from dataclasses import dataclass

import numpy as np
import torch


def load_gray(path):
    with np.load(str(path)) as z:
        return z["gray96"].astype(np.float32)  # T,96,96


def normalise(x88):
    return torch.from_numpy(((x88 / 255.0 - 0.421) / 0.165).astype(np.float32))


def eval_tensor(path):
    g = load_gray(path)
    return normalise(g[:, 4:92, 4:92])  # T,88,88


@dataclass
class AugCfg:
    speed: tuple = None        # (lo, hi) playback-rate factor; >1 = faster (fewer frames)
    trunc: float = 0.0         # max seconds cut at each end
    trunc_p: float = 0.5       # probability per end
    affine: tuple = None       # (roll_deg, trans_px, scale_frac) std of the smooth shake (per clip)
    photo: bool = False
    p: float = 0.8             # probability that the geometric / photometric families are applied to a clip
    time_mask: bool = True
    oof: float = 0.0           # PLAN 7.23 T6: probability per clip of a black out-of-frame wedge

    def trivial(self):
        return not (self.speed or self.trunc or self.affine or self.photo or self.oof)


def _traj(rng, T, std, fps=25.0):
    """Smooth zero-mean-ish trajectory: random offset + two sinusoids (0.3-4 Hz) with random phase."""
    t = np.arange(T) / fps
    off = rng.gauss(0, std)
    s = np.zeros(T)
    for _ in range(2):
        f = rng.uniform(0.3, 4.0); ph = rng.uniform(0, 2 * math.pi); amp = abs(rng.gauss(0, std))
        s += amp * np.sin(2 * math.pi * f * t + ph)
    return off + s / math.sqrt(2)


def _warp(g, rot, tx, ty, ls):
    """Per-frame similarity warp about the box centre (rot deg, shift px, log-scale), bilinear, border replicate."""
    import torch.nn.functional as F
    T = g.shape[0]
    th = np.deg2rad(rot); sc = np.exp(ls)
    # output pixel -> input pixel in normalised coords (align_corners=False, 96 px => 1 px = 2/96)
    a = np.cos(th) / sc; b = np.sin(th) / sc
    A = np.zeros((T, 2, 3), np.float32)
    A[:, 0, 0] = a; A[:, 0, 1] = -b; A[:, 1, 0] = b; A[:, 1, 1] = a
    A[:, 0, 2] = -tx * 2 / 96; A[:, 1, 2] = -ty * 2 / 96
    x = torch.from_numpy(g).unsqueeze(1)
    grid = F.affine_grid(torch.from_numpy(A), x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)[:, 0].numpy()


def _oof(g, rng):
    """PLAN 7.23 T6: black half-plane wedge from one box edge (devcrop BORDER_CONSTANT 0 when the mouth box passes the
    camera frame). Side uniform, edge tilt +-20 deg, depth 2-35 % of the box at clip start / end, linear drift."""
    T = g.shape[0]; side = rng.randrange(4); ang = math.radians(rng.uniform(-20, 20))
    f0, f1 = rng.uniform(0.02, 0.35), rng.uniform(0.02, 0.35)
    vv, uu = np.mgrid[0:96, 0:96].astype(np.float32)
    d = (vv, 95 - vv, uu, 95 - uu)[side]; t = (uu - 47.5) if side < 2 else (vv - 47.5)
    d = d * math.cos(ang) + t * math.sin(ang); g = g.copy()
    for i in range(T):
        f = f0 + (f1 - f0) * (i / max(T - 1, 1)); g[i][d < f * 96] = 0.0
    return g


def _blur(g, sigma):
    import torch.nn.functional as F
    r = int(math.ceil(3 * sigma)); k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); k = (k / k.sum()).astype(np.float32)
    x = torch.from_numpy(g).unsqueeze(1); kt = torch.from_numpy(k)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), kt.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), kt.view(1, 1, -1, 1))
    return x[:, 0].numpy()


def train_tensor(path, rng, cfg: AugCfg):
    g = load_gray(path)
    T = g.shape[0]
    if cfg.speed:  # resample frame index: rate f -> new length round(T / f)
        f = rng.uniform(*cfg.speed)
        n = max(2, int(round(T / f)))
        idx = np.clip(np.round(np.arange(n) * f).astype(int), 0, T - 1)
        g = g[idx]; T = n
    if cfg.trunc > 0:  # hold-to-talk truncation: drop up to trunc seconds at either end (keep >= 60 % of the clip)
        cut = int(round(cfg.trunc * 25))
        a = rng.randint(0, cut) if rng.random() < cfg.trunc_p else 0
        b = rng.randint(0, cut) if rng.random() < cfg.trunc_p else 0
        if T - a - b >= max(8, int(0.6 * T)):
            g = g[a:T - b]; T = g.shape[0]
    if cfg.affine and rng.random() < cfg.p:
        rd, tp, sc = cfg.affine
        rot, tx, ty, ls = _traj(rng, T, rd), _traj(rng, T, tp), _traj(rng, T, tp), _traj(rng, T, sc)
        g = _warp(g, rot, tx, ty, ls)
    if cfg.photo and rng.random() < cfg.p:
        c = rng.uniform(0.7, 1.3); b = rng.uniform(-25, 25); gam = math.exp(rng.uniform(-0.35, 0.35))
        g = np.clip((np.clip(g, 0, 255) / 255.0) ** gam * 255.0, 0, 255)
        m = g.mean()
        g = np.clip((g - m) * c + m + b, 0, 255)
        if rng.random() < 0.3:
            g = _blur(g, rng.uniform(0.3, 1.2))
        ns = rng.uniform(0, 4)
        if ns > 0.5:
            nrng = np.random.default_rng(rng.getrandbits(32))
            g = np.clip(g + nrng.normal(0, ns, g.shape), 0, 255)
    if cfg.oof and rng.random() < cfg.oof:
        g = _oof(g, rng)
    y0, x0 = rng.randint(0, 8), rng.randint(0, 8)
    x = g[:, y0:y0 + 88, x0:x0 + 88] / 255.0
    if cfg.time_mask:
        for _ in range(int((T + 25 - 0.1) // 25)):
            t = rng.randrange(0, 10)
            if T - t <= 0 or t == 0:
                continue
            s0 = rng.randrange(0, T - t)
            x[s0:s0 + t] = 0
    return torch.from_numpy(((x - 0.421) / 0.165).astype(np.float32))
