"""PLAN 7.31.3 H1: handheld transfer. Each kept C2 clip (pools a25/man/x1200_v7h<f>.jsonl) gets the frame-by-frame face motion of a
real in-home clip and is re-cropped by devcrop, giving pools x1200_v7h<f>_hh with the same ids, text and generated content.
Donors (day-fold rule): pool h<f> carries first frames from fold f's days and trains models that hold out the OTHER fold's days, so its
donors are in-home clips of fold f (never a held-out day's motion). Donor per clip: Random(20261209 + f) choice over fold f's clips.
Motion (from the donor's devcrop npz, matrix = raw -> 256 mean-face affine, NaN where no face; NaN frames linearly interpolated):
  per frame t: A_t = inv(M_t) (256 -> raw); face scale s_t = sqrt|det A_t|, angle th_t, anchor u_t = A_t . c (c = the 256-frame mouth
  centre, median of `center`); relative motion du_t = (u_t - mean u) / mean s (face units), dth_t = th_t - mean th, rho_t = s_t / mean s.
  Donors shorter than the clip are extended ping-pong (reflect). Motion is applied as a similarity warp about the generated clip's own
  mean anchor a: x' = a + rho_t R(dth_t)(x - a) + du_t * s_gen (s_gen = the generated clip's mean face scale), cv2.warpAffine, LANCZOS4,
  BORDER_REPLICATE, on the 768 raw clip (the one the C2 manifest used, from its gen dir's devcrop_manifest.jsonl); libx264 crf 12, 25 fps.
Modes (devcrop env: cv2, numpy):
  h1_warp.py warp <f> <shard> <nshards>   -> a31/h1/F<f>/raw/<id>.mp4 + per-shard plan rows (donor, frames)
  h1_warp.py prep <f>                     -> a31/h1/F<f>/devcrop_manifest.jsonl (all warped clips)
  h1_warp.py manifest <f>                 -> a25/man/x1200_v7h<f>_hh.jsonl (rows whose new npz exists and has < 5 % missing)
Counts only leave the cluster."""
import json, os, random, subprocess, sys
from pathlib import Path
import numpy as np

SV = Path("/scratch/pa2753/synvid"); OUT = SV / "a31/h1"; FFMPEG = str(SV / "envs/latentsync/bin/ffmpeg")
FOLD = {"2026-10-28": 1, "2026-10-29": 1, "2026-11-02": 1, "2026-10-30": 2, "2026-10-31": 2, "2026-11-03": 2, "2026-11-04": 2}
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
MODE, F = sys.argv[1], int(sys.argv[2]); assert F in (1, 2)
OF = OUT / f"F{F}"; (OF / "raw").mkdir(parents=True, exist_ok=True); (OF / "npz").mkdir(exist_ok=True)


def interp_nan(x):
    x = np.array(x, np.float64); n = len(x); ok = ~np.isnan(x).reshape(n, -1).any(1)
    if ok.sum() < 2: return None
    idx = np.arange(n)
    for j in range(x.reshape(n, -1).shape[1]):
        col = x.reshape(n, -1)[:, j]; col[~ok] = np.interp(idx[~ok], idx[ok], col[ok])
    return x


def params(npz):
    """per-frame similarity params of the face in raw pixels: scale, angle, anchor (mouth centre)."""
    z = np.load(npz, allow_pickle=True); M = interp_nan(z["matrix"])
    if M is None: return None
    c = np.nanmedian(z["center"].astype(np.float64), 0)
    A = np.stack([np.linalg.inv(np.vstack([m, [0, 0, 1]]))[:2] for m in M])
    s = np.sqrt(np.abs(np.linalg.det(A[:, :, :2]))); th = np.arctan2(A[:, 1, 0], A[:, 0, 0])
    u = A[:, :, :2] @ c + A[:, :, 2]
    return s, np.unwrap(th), u


def donor_motion(npz):
    p = params(npz)
    if p is None: return None
    s, th, u = p; sm = s.mean()
    return (u - u.mean(0)) / sm, th - th.mean(), s / sm


def extend(a, n):
    if len(a) >= n: return a[:n]
    out = list(a)
    while len(out) < n: out += list(a[::-1][1:]) + list(a[1:])
    return np.array(out[:n])


if MODE == "warp":
    import cv2
    shard, nsh = int(sys.argv[3]), int(sys.argv[4])
    cov = json.load(open(SV / "a23/cov/covariates.json"))
    donors = sorted((r["id"], r["video_path"]) for r in jl(SV / "a29/split/roles/a20_home.jsonl") if FOLD[cov[r["id"]]["date"]] == F)
    pool = jl(SV / f"a25/man/x1200_v7h{F}.jsonl"); src = {}
    for k in range(12):
        for r in jl(SV / f"a27/x/gen_F{F}_c{k:02d}/devcrop_manifest.jsonl"): src[r["id"]] = r["video"]
    rng = random.Random(20261209 + F); pick = {r["id"]: donors[rng.randrange(len(donors))] for r in pool}  # drawn in pool order, all shards
    plan = []
    for i, r in enumerate(pool):
        if i % nsh != shard: continue
        cid = r["id"]; dst = OF / "raw" / f"{cid}.mp4"; did, dnpz = pick[cid]
        mot = donor_motion(dnpz); gp = params(r["video_path"])
        if mot is None or gp is None: plan.append(dict(id=cid, donor=did, skip="no face track")); continue
        if not dst.exists():
            cap = cv2.VideoCapture(src[cid]); frames = []
            while True:
                ok, fr = cap.read()
                if not ok: break
                frames.append(fr)
            n = len(frames); du, dth, rho = (extend(m, n) for m in mot)
            s_gen = gp[0].mean(); a = gp[2].mean(0); H, W = frames[0].shape[:2]
            p = subprocess.Popen([FFMPEG, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "25",
                                  "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(dst) + ".tmp.mp4"], stdin=subprocess.PIPE)
            for t, fr in enumerate(frames):
                R = rho[t] * np.array([[np.cos(dth[t]), -np.sin(dth[t])], [np.sin(dth[t]), np.cos(dth[t])]])
                T = a - R @ a + du[t] * s_gen
                p.stdin.write(cv2.warpAffine(fr, np.hstack([R, T[:, None]]), (W, H), flags=cv2.INTER_LANCZOS4,
                                             borderMode=cv2.BORDER_REPLICATE).tobytes())
            p.stdin.close(); assert p.wait() == 0; os.replace(str(dst) + ".tmp.mp4", dst)
        plan.append(dict(id=cid, donor=did, video=str(dst)))
    (OF / f"plan_{shard}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in plan))
    print("shard", shard, "done", len(plan), "skipped", sum("skip" in x for x in plan))

elif MODE == "prep":
    rows = [x for p in sorted(OF.glob("plan_*.jsonl")) for x in jl(p) if "video" in x]
    (OF / "devcrop_manifest.jsonl").write_text("".join(json.dumps(dict(id=x["id"], video=x["video"])) + "\n" for x in rows))
    print("devcrop manifest", len(rows))

elif MODE == "manifest":
    pool = jl(SV / f"a25/man/x1200_v7h{F}.jsonl"); out, drop = [], 0
    for r in pool:
        f = OF / "npz" / f"{r['id']}.npz"
        if not f.exists(): drop += 1; continue
        z = np.load(f, allow_pickle=True)
        if z["missing"].mean() > 0.05: drop += 1; continue
        out.append({**r, "video_path": str(f), "domain": f"x1200_v7h{F}_hh"})
    (SV / f"a25/man/x1200_v7h{F}_hh.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
    rep = dict(fold=F, pool=len(pool), kept=len(out), dropped=drop)
    (OF / "manifest.json").write_text(json.dumps(rep) + "\n"); print(json.dumps(rep))
    if len(out) < 0.9 * len(pool): print("H1 STOP: kept < 90 % of the C2 pool"); sys.exit(3)
