"""PLAN 7.23 T6: trainer copy with an out-of-frame black-wedge augmentation (--aug-oof P).
Reads $SV/v1/code/{usr2_ft_v1.py,s3d_video.py} (unchanged) and writes patched copies to $SV/a23/code/train/. With
--aug-oof 0 the patched trainer draws no extra random numbers, so it is the T0 recipe exactly.
The wedge: black (0) half-plane entering the 96 box from one edge (side uniform), edge tilted +-20 deg, covered depth
2-35 % of the box at clip start and end (linear drift), applied after the photometric family (devcrop's black stays 0),
before the random 88 crop. Probability P per training clip. usage: a23_patch_t6.py   (text only, login node OK)"""
from pathlib import Path

SV = Path("/scratch/pa2753/synvid"); SRC = SV / "v1/code"; DST = SV / "a23/code/train"; DST.mkdir(parents=True, exist_ok=True)


def sub(s, a, b):
    assert s.count(a) == 1, f"patch anchor not unique / missing: {a[:70]!r}"
    return s.replace(a, b)


v = (SRC / "s3d_video.py").read_text()
v = sub(v, "    time_mask: bool = True\n", "    time_mask: bool = True\n    oof: float = 0.0           # PLAN 7.23 T6: probability per clip of a black out-of-frame wedge\n")
v = sub(v, "        return not (self.speed or self.trunc or self.affine or self.photo)",
        "        return not (self.speed or self.trunc or self.affine or self.photo or self.oof)")
v = sub(v, "def _blur(g, sigma):", '''def _oof(g, rng):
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


def _blur(g, sigma):''')
v = sub(v, "    y0, x0 = rng.randint(0, 8), rng.randint(0, 8)\n    x = g[:, y0:y0 + 88, x0:x0 + 88] / 255.0",
        "    if cfg.oof and rng.random() < cfg.oof:\n        g = _oof(g, rng)\n    y0, x0 = rng.randint(0, 8), rng.randint(0, 8)\n    x = g[:, y0:y0 + 88, x0:x0 + 88] / 255.0")
(DST / "s3d_video.py").write_text(v)

t = (SRC / "usr2_ft_v1.py").read_text()
t = sub(t, "photo=a.aug_photo, p=a.aug_p, time_mask=not a.no_time_mask)", "photo=a.aug_photo, p=a.aug_p, time_mask=not a.no_time_mask, oof=a.aug_oof)")
t = sub(t, '"aug_photo": a.aug_photo, "aug_p": a.aug_p,', '"aug_photo": a.aug_photo, "aug_p": a.aug_p, "aug_oof": a.aug_oof,')
t = sub(t, '    ap.add_argument("--aug-photo", action="store_true"',
        '    ap.add_argument("--aug-oof", type=float, default=0.0, help="train: P(black out-of-frame wedge) per clip (PLAN 7.23 T6)")\n'
        '    ap.add_argument("--aug-photo", action="store_true"')
(DST / "usr2_ft_v1.py").write_text(t)
print("patched ->", DST)
