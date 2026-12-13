"""PLAN 7.24a: build the a24x trainer copies with the new flags. Sources are never edited; every replacement is asserted
to match exactly once; source and output md5 are written to patch_md5.json next to the outputs.

  s3d_video.py   <- v1/code/s3d_video.py     + AugCfg.photo_wide (contrast x0.7-1.6, brightness +-35; same rng draws)
  usr2_ft_v1.py  <- v1/code/usr2_ft_v1.py    + --aug-photo-wide                                  (T0_*, Lph, T0_nophoto)
  usr2_ft_d.py   <- v1/code/usr2_ft_d.py     + --aug-photo-wide, --syn-end, --syn-freeze-fe / --syn-freeze-enc  (D arms)

--syn-end N: synthetic rows only while step < N (updates 1..N); afterwards no synthetic draw at all (real only).
--syn-freeze-fe: on a synthetic sample, encoder.frontend_v is .eval() + requires_grad_(False) for that forward / backward
  and restored afterwards (no gradient, BatchNorm statistics frozen). --syn-freeze-enc: the whole model.encoder (front-end,
  linear_v, conformer blocks incl. their BatchNorm, after_norm) the same way; synthetic clips then train only the decoder and
  the CTC heads. Not combinable with --dbn, --freeze, --lora.
With every new flag off the outputs draw the same random numbers in the same order as their sources (gate in t_gate.sbatch).
usage: python patch_a24x.py <synvid root> <out dir>
"""
import hashlib
import json
import sys
from pathlib import Path

SV, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)


def md5(b):
    return hashlib.md5(b).hexdigest()


def rep(s, old, new, name):
    n = s.count(old)
    assert n == 1, f"{name}: anchor found {n}x: {old[:80]!r}"
    return s.replace(old, new)


rec = {}

# ---- s3d_video.py
src = SV / "v1/code/s3d_video.py"; s = src.read_text()
s = rep(s, "    photo: bool = False\n",
        "    photo: bool = False\n    photo_wide: bool = False   # PLAN 7.24 L3: contrast x0.7-1.6, brightness +-35 (same draws)\n", "s3d")
s = rep(s, "        c = rng.uniform(0.7, 1.3); b = rng.uniform(-25, 25); gam = math.exp(rng.uniform(-0.35, 0.35))\n",
        "        c = rng.uniform(0.7, 1.6 if cfg.photo_wide else 1.3); b = rng.uniform(-35, 35) if cfg.photo_wide else rng.uniform(-25, 25)\n"
        "        gam = math.exp(rng.uniform(-0.35, 0.35))\n", "s3d")
(OUT / "s3d_video.py").write_text(s); rec["s3d_video.py"] = {"src": str(src), "src_md5": md5(src.read_bytes()), "out_md5": md5(s.encode())}

AUG_OLD = "                           photo=a.aug_photo, p=a.aug_p, time_mask=not a.no_time_mask)\n"
AUG_NEW = ("                           photo=a.aug_photo, p=a.aug_p, time_mask=not a.no_time_mask, photo_wide=a.aug_photo_wide)\n"
           "    assert not a.aug_photo_wide or a.aug_photo, \"--aug-photo-wide needs --aug-photo\"\n")
ARG_OLD = '    ap.add_argument("--aug-photo", action="store_true", help="train: brightness / contrast / gamma / blur / noise")\n'
ARG_NEW = ARG_OLD + '    ap.add_argument("--aug-photo-wide", action="store_true", help="train (PLAN 7.24 L3): photometric contrast x0.7-1.6, brightness +-35")\n'
HDR_OLD = '"aug_photo": a.aug_photo, "aug_p": a.aug_p, "extra_train_roles"'
HDR_NEW = '"aug_photo": a.aug_photo, "aug_photo_wide": a.aug_photo_wide, "aug_p": a.aug_p, "extra_train_roles"'

# ---- usr2_ft_v1.py
src = SV / "v1/code/usr2_ft_v1.py"; s = src.read_text()
s = rep(s, AUG_OLD, AUG_NEW, "v1"); s = rep(s, ARG_OLD, ARG_NEW, "v1"); s = rep(s, HDR_OLD, HDR_NEW, "v1")
(OUT / "usr2_ft_v1.py").write_text(s); rec["usr2_ft_v1.py"] = {"src": str(src), "src_md5": md5(src.read_bytes()), "out_md5": md5(s.encode())}

# ---- usr2_ft_d.py
src = SV / "v1/code/usr2_ft_d.py"; s = src.read_text()
s = rep(s, AUG_OLD, AUG_NEW, "d"); s = rep(s, ARG_OLD, ARG_NEW, "d"); s = rep(s, HDR_OLD, HDR_NEW, "d")
s = rep(s, '    if a.dbn: print(f"dbn: {len(bns)} BatchNorm modules", flush=True); assert bns, "--dbn but no BatchNorm"\n',
        '    if a.dbn: print(f"dbn: {len(bns)} BatchNorm modules", flush=True); assert bns, "--dbn but no BatchNorm"\n'
        '    fzm = []  # PLAN 7.24 W2: modules frozen on synthetic samples\n'
        '    if a.syn_freeze_fe or a.syn_freeze_enc:\n'
        '        assert not (a.syn_freeze_fe and a.syn_freeze_enc), "--syn-freeze-fe and --syn-freeze-enc are exclusive"\n'
        '        assert not a.dbn and a.freeze == "none" and not a.lora, "--syn-freeze-* excludes --dbn / --freeze / --lora"\n'
        '        fzm = [model.encoder.frontend_v] if a.syn_freeze_fe else [model.encoder]\n'
        '        print(f"syn-freeze {\'fe\' if a.syn_freeze_fe else \'enc\'}: {sum(p_.numel() for m_ in fzm for p_ in m_.parameters())} params frozen on synthetic samples", flush=True)\n'
        '    print(f"syn-end {a.syn_end}", flush=True)\n', "d")
s = rep(s, "            if ts and step >= a.syn_start:\n",
        "            if ts and step >= a.syn_start and (a.syn_end <= 0 or step < a.syn_end):\n", "d")
s = rep(s, "            v = load_tr(p) if p is not None else None\n",
        "            if use_syn and fzm:\n"
        "                for m_ in fzm: m_.eval(); m_.requires_grad_(False)\n"
        "            v = load_tr(p) if p is not None else None\n", "d")
s = rep(s, "            loss.backward(); tot += float(loss)\n",
        "            loss.backward(); tot += float(loss)\n"
        "            if use_syn and fzm:\n"
        "                for m_ in fzm: m_.train(); m_.requires_grad_(True)\n", "d")
s = rep(s, '    ap.add_argument("--dbn", action="store_true")\n',
        '    ap.add_argument("--dbn", action="store_true")\n'
        '    ap.add_argument("--syn-end", type=int, default=0, help="PLAN 7.24 W3: synthetic rows only for steps < N (0 = off)")\n'
        '    ap.add_argument("--syn-freeze-fe", action="store_true", help="PLAN 7.24 W2: visual front-end frozen (eval, no grad) on synthetic samples")\n'
        '    ap.add_argument("--syn-freeze-enc", action="store_true", help="PLAN 7.24 W2: whole encoder frozen (eval, no grad) on synthetic samples")\n', "d")
s = rep(s, '            rec["syn_seen"] = n_syn\n', '            rec["syn_seen"] = n_syn; rec["syn_end"] = a.syn_end; rec["syn_freeze"] = "fe" if a.syn_freeze_fe else ("enc" if a.syn_freeze_enc else "")\n', "d")
(OUT / "usr2_ft_d.py").write_text(s); rec["usr2_ft_d.py"] = {"src": str(src), "src_md5": md5(src.read_bytes()), "out_md5": md5(s.encode())}

(OUT / "patch_md5.json").write_text(json.dumps(rec, indent=1) + "\n")
print(json.dumps(rec, indent=1))
