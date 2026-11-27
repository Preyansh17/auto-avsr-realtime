"""A24 S3 (PLAN.md 7.3): (a) same-sentence side-by-side videos, (b) LTX zero-shot clips retimed to real pace. CPU, devcrop env.

(a) sbs   per heldout30 sentence, two mp4s (cluster only, patient frames):
          crop96: devcrop grey 96x96 (what USR sees), x2 nearest, one tile per source, left to right:
                  real | LTX zero-shot | A22 pace | A23a active | A23b fast prompt | LoRA 725 | LoRA vidonly s1000
          raw:    mouth-centred square of the raw frame (side 2.5 x mouth width, from devcrop landmarks), 256 px:
                  real | LTX zero-shot | LoRA 725
          Tiles start together at frame 0; a finished tile holds its last frame with a red bar under it.
(b) retime  LTX zero-shot devcrop clips (a21/ltx) with the active-speech span (a21/pace.json, ApNet aperture speed)
          resampled to the real clip's active length (nearest frame, i.e. played faster; no blending), lead and tail kept.
          Writes a G4-style dir a24/s3/retime/g5 (a/rows.jsonl + clips, links real_a and apnet.pth) for judge + g4.py score.
usage: s3.py sbs | s3.py retime"""
import json, os, sys
import av, cv2
import numpy as np

SV = "/scratch/pa2753/synvid"; O = f"{SV}/a24/s3"; FFMPEG = f"{SV}/envs/latentsync/bin/ffmpeg"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
items = jl(f"{SV}/a21/gate/items.jsonl")
real_id = {r["sid"]: r["real_id"] for r in jl(f"{SV}/t2m2/g4/a/items.jsonl")}
pool = {r["id"]: r for r in jl(f"{SV}/t2m2/pool/pool.jsonl")}


def u8(p):
    with np.load(p, allow_pickle=True) as z:
        return np.clip(np.rint(z["gray96"].astype(np.float32)), 0, 255).astype(np.uint8)


def kept(g):
    ok = {}
    for r in sorted(jl(f"{SV}/a21/{g}/check.jsonl"), key=lambda r: r["seed"]):
        if r["ok"]:
            ok.setdefault(r["sid"], r)
    return ok


def write(frames, path, size):  # frames: list of HxWx3 uint8 BGR
    h, w = frames[0].shape[:2]
    subprocess_in = np.stack(frames).tobytes()
    import subprocess
    subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "25", "-i", "-",
                    "-c:v", "libx264", "-crf", str(size), "-pix_fmt", "yuv420p", path], input=subprocess_in, check=True)


def tile_strip(seqs, labels, side):
    T = max(len(s) for s in seqs); out = []
    for t in range(T):
        row = []
        for s, lab in zip(seqs, labels):
            f = s[min(t, len(s) - 1)]
            f = cv2.resize(f, (side, side), interpolation=cv2.INTER_NEAREST if f.shape[0] < side else cv2.INTER_AREA)
            f = cv2.cvtColor(f, cv2.COLOR_GRAY2BGR) if f.ndim == 2 else f
            pad = np.full((22, side, 3), 255, np.uint8)
            cv2.putText(pad, lab, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
            if t >= len(s):
                pad[-4:] = (0, 0, 255)
            row.append(np.concatenate([f, pad], 0))
        out.append(np.concatenate(row, 1))
    return out


def raw_roi(video, npz_path, side=256):
    z = np.load(npz_path, allow_pickle=True); pts, miss, tz = z["points"], z["missing"].astype(bool), z["pts"]
    fr = []
    with av.open(video) as c:
        first = None
        for n, f in enumerate(c.decode(video=0)):
            t = float(f.time if f.time is not None else n / 30.); first = t if first is None else first
            fr.append((t - first, f.to_ndarray(format="bgr24")))
    ts = np.array([t for t, _ in fr]); ok = np.nonzero(~miss)[0]
    c0 = np.median(pts[ok][:, 8:28].mean(1), 0); w = float(np.median(np.linalg.norm(pts[ok][:, 14] - pts[ok][:, 8], axis=1)))
    h = 1.25 * w; out = []
    for k in range(len(tz)):
        img = fr[int(np.argmin(np.abs(ts - (tz[k] - tz[0]))))][1]; H, W = img.shape[:2]
        x0, y0 = int(max(c0[0] - h, 0)), int(max(c0[1] - h, 0)); x1, y1 = int(min(c0[0] + h, W)), int(min(c0[1] + h, H))
        out.append(cv2.resize(img[y0:y1, x0:x1], (side, side), interpolation=cv2.INTER_AREA))
    return out


if sys.argv[1] == "sbs":
    os.makedirs(f"{O}/sbs", exist_ok=True)
    G = [("LTX zero-shot", "ltx"), ("A22 pace", "ltx_pace"), ("A23a active", "ltx_active"), ("A23b fast", "ltx_fast"),
         ("LoRA 725", "ltx_lora"), ("LoRA vidonly", "ltx_lora_vidonly_s1000")]
    K = {g: kept(g) for _, g in G}
    for it in items:
        sid = it["sid"]; rid = real_id[sid]
        seqs = [u8(f"{SV}/t2m2/crops/npz/{rid}.npz")]; labs = ["real"]  # G0 dropped (Preyansh 2026-11-22: trained from scratch)
        for lab, g in G:
            p = f"{SV}/a21/{g}/npz/{sid}.npz"
            if sid in K[g] and os.path.exists(p):
                seqs.append(u8(p)); labs.append(lab)
        write(tile_strip(seqs, labs, 192), f"{O}/sbs/{sid}_crop96.mp4", 12)
        raws, rl = [raw_roi(pool[rid]["video"], f"{SV}/t2m2/crops/npz/{rid}.npz")], ["real (raw)"]
        for lab, g in (("LTX zero-shot", "ltx"), ("LoRA 725", "ltx_lora")):
            if sid in K[g] and os.path.exists(f"{SV}/a21/{g}/npz/{sid}.npz"):
                raws.append(raw_roi(K[g][sid]["path"], f"{SV}/a21/{g}/npz/{sid}.npz")); rl.append(lab + " (raw)")
        write(tile_strip(raws, rl, 256), f"{O}/sbs/{sid}_raw.mp4", 16)
        print(sid, labs, flush=True)
elif sys.argv[1] == "retime":
    R = f"{O}/retime/g5"; os.makedirs(f"{R}/a/clips", exist_ok=True); os.makedirs(f"{O}/retime/npz", exist_ok=True)
    pace = json.load(open(f"{SV}/a21/pace.json")); L = {r["sid"]: r for r in pace["a"]}; Rr = {r["sid"]: r for r in pace["real_a"]}
    rows_in = {r["sid"]: r for r in jl(f"{SV}/a21/ltx/g5/a/rows.jsonl")}; rows, rep = [], []
    for sid, r in rows_in.items():
        l, q = L.get(sid), Rr.get(sid)
        if not r["valid"] or not l or not q or l.get("active") is None or q.get("active") is None:
            continue
        with np.load(r["npz_path"], allow_pickle=True) as z:
            g = z["gray96"].astype(np.float32); miss = z["missing"].astype(bool)
        a0 = int(round(l["lead"] * 25)); n_act = int(round(l["active"] * 25)); a1 = a0 + n_act
        n_new = max(2, int(round(q["active"] * 25)))
        idx = np.concatenate([np.arange(a0), np.rint(np.linspace(a0, a1 - 1, n_new)).astype(int), np.arange(a1, len(g))])
        g2, m2 = g[idx], miss[idx]
        np.savez(f"{O}/retime/npz/{sid}.npz", gray96=g2.astype(np.float16), missing=m2)
        mp4 = f"{R}/a/clips/{sid}.mp4"; fr = np.clip(np.rint(g2), 0, 255).astype(np.uint8)
        write([cv2.cvtColor(f, cv2.COLOR_GRAY2BGR) for f in fr], mp4, 12)
        rows.append(dict(r, video_path=mp4, npz_path=f"{O}/retime/npz/{sid}.npz", frames=len(g2)))
        rep.append(dict(sid=sid, frames_before=len(g), frames_after=len(g2), active_before=n_act, active_after=n_new, speedup=round(n_act / n_new, 3)))
    open(f"{R}/a/rows.jsonl", "w").write("".join(json.dumps(x) + "\n" for x in rows))
    for n in ("real_a", "apnet.pth"):
        if not os.path.lexists(f"{R}/{n}"):
            os.symlink(f"{SV}/t2m2/g4/{n}", f"{R}/{n}")
    json.dump(rep, open(f"{O}/retime/report.json", "w"), indent=1)
    sp = [x["speedup"] for x in rep]
    print(json.dumps(dict(clips=len(rows), speedup_median=float(np.median(sp)), speedup_range=[min(sp), max(sp)])))
