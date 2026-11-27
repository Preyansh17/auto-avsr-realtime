"""A24 S1 + S2 (PLAN.md 7.3): stage-by-stage pipeline audit and recording-device audit. CPU, devcrop env.

Stages (same 30 heldout30 sentences):
  A   raw source video (real reference clip, and the s3 template clip that gave the LTX first frame), mouth ROI
  B   768 first frame given to LTX (a21/gate/frames), mouth ROI
  B'  768 LoRA training clip (a21/lora/clips), mouth ROI, vs its own source (A) on the same 25 Hz samples
  C   raw LTX output mp4 (768, 25 fps), mouth ROI
  D   devcrop grey 96x96 npz (centre 88 = what USR sees)
  E   96x96 crf-12 judge mp4 decoded again (vs D)
Mouth ROI = square of side 2 x mouth width (68-pt 48..54) round the mouth centre, grey, resized to 96x96 (INTER_AREA), so
contrast / sharpness numbers are on the same scale at every stage. Native mouth width in pixels is reported separately.
Metrics: contrast = std of grey, brightness = mean grey, sharp = Laplacian variance (g4.py kernel, valid region),
scale = devcrop affine scale (source px -> 256 mean-face px; < 1 means the source face is shrunk with INTER_LINEAR).
S2: per pool source (device) the same D metrics + scale + mouth width for every pool npz, and the real heldout30 judge
WER split by device. Device label inferred from container metadata (PLAN 7.1): s3/s3ov = MacBook, v34/real = iPhone.
usage: audit.py            -> /scratch/pa2753/synvid/a24/audit/{audit.json, summary.md, sheets/*.png}
Outputs with patient frames (sheets) stay on the cluster (PLAN 7.4 answer 1)."""
import glob, json, os, random, sys
from statistics import median
import av, cv2
import numpy as np

SV = "/scratch/pa2753/synvid"; O = f"{SV}/a24/audit"; os.makedirs(f"{O}/sheets", exist_ok=True)
GENS = [g for g in ["ltx", "ltx_lora", "ltx_lora_vidonly_s1000", "ltx_lora_s2000_w05", "ltx_pace", "ltx_active", "ltx_fast"]
        if os.path.exists(f"{SV}/a21/{g}/check.jsonl")]
DEVICE = dict(s3="macbook", s3ov="macbook", v34="iphone", real="iphone")
GW = np.array([0.2989, 0.587, 0.114], np.float32)
K = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
pool = {r["id"]: r for r in jl(f"{SV}/t2m2/pool/pool.jsonl")}
items = jl(f"{SV}/a21/gate/items.jsonl")
real_id = {r["sid"]: r["real_id"] for r in jl(f"{SV}/t2m2/g4/a/items.jsonl")}


def gray(rgb):
    return (rgb.astype(np.float32) @ GW) if rgb.ndim == 3 else rgb.astype(np.float32)


def lap(g):
    return float(cv2.filter2D(g, cv2.CV_32F, K)[1:-1, 1:-1].var())


def stats(g):  # g: 2-D float grey
    return dict(contrast=float(g.std()), bright=float(g.mean()), sharp=lap(g))


def roi(g, pts):
    """mouth ROI of a full frame, resized to 96x96; pts = 28 devcrop points in this frame's pixel coords."""
    m = pts[8:28]; c = m.mean(0); w = float(np.linalg.norm(pts[14] - pts[8])); h = w  # side = 2w
    x0, y0 = int(round(c[0] - h)), int(round(c[1] - h)); x1, y1 = int(round(c[0] + h)), int(round(c[1] + h))
    H, W = g.shape
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None, w
    return cv2.resize(g[y0:y1, x0:x1], (96, 96), interpolation=cv2.INTER_AREA if (x1 - x0) > 96 else cv2.INTER_LINEAR), w


def decode(path):
    """all frames (RGB uint8) with pts relative to the first frame, as devcrop reads them (PyAV)."""
    out = []
    with av.open(path) as c:
        first = None
        for n, f in enumerate(c.decode(video=0)):
            t = float(f.time if f.time is not None else n / 30.)
            first = t if first is None else first
            out.append((t - first, f.to_ndarray(format="rgb24")))
    return out


def npz(path):
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def scale(m):
    return float(np.sqrt(abs(np.linalg.det(m[:, :2].astype(np.float64)))))


def agg(rows):
    keys = rows[0].keys() if rows else []
    return {k: float(median([r[k] for r in rows if r.get(k) is not None and np.isfinite(r[k])])) for k in keys
            if any(r.get(k) is not None and np.isfinite(r[k]) for r in rows)}


def stage_A(video, z, every=1, pts_map=None):
    """raw source frames matched to the devcrop 25 Hz samples; ROI metrics + native mouth width + affine scale."""
    fr = decode(video); ts = np.array([t for t, _ in fr]); rows = []
    for k in range(0, len(z["pts"]), every):
        if z["missing"][k] or not np.isfinite(z["points"][k]).all():
            continue
        j = int(np.argmin(np.abs(ts - (z["pts"][k] - z["pts"][0]))))
        r, w = roi(gray(fr[j][1]), z["points"][k])
        if r is None:
            continue
        rows.append(dict(**stats(r), mouth_px=w, scale=scale(z["matrix"][k])))
    return rows, fr


def stage_D(z):
    rows = []
    for k in range(len(z["gray96"])):
        if z["missing"][k]:
            continue
        g = z["gray96"][k].astype(np.float32)[4:92, 4:92]
        rows.append(stats(g))
    return rows


def stage_E(mp4, z):
    cap = cv2.VideoCapture(mp4); dec = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        dec.append(f[..., 0].astype(np.float32))
    ref = np.clip(np.rint(z["gray96"].astype(np.float32)), 0, 255)
    n = min(len(dec), len(ref)); rows = []
    for k in range(n):
        mse = float(((dec[k] - ref[k]) ** 2).mean())
        rows.append(dict(**stats(dec[k][4:92, 4:92]), psnr=10 * np.log10(255 ** 2 / max(mse, 1e-6))))
    return rows


def first_kept(g):
    ok = {}
    for r in sorted(jl(f"{SV}/a21/{g}/check.jsonl"), key=lambda r: r["seed"]):
        if r["ok"]:
            ok.setdefault(r["sid"], r)
    return ok


def ratio(a, b, k):
    return a[k] / b[k] if a.get(k) and b.get(k) else None


REST = os.environ.get("AUDIT_PART") == "rest"
res = json.load(open(f"{O}/audit.json")) if REST else dict(gens=GENS, sentences={}, lora_train=[], s2={})
res["lora_train"], res["s2"] = [], {}
sheets = set(it["sid"] for it in items[:6])
for it in ([] if REST else items):
    sid = it["sid"]; S = res["sentences"][sid] = dict(text=it["text"])
    # real reference: A, D, E
    rid = real_id[sid]; zr = npz(f"{SV}/t2m2/crops/npz/{rid}.npz")
    S["real"] = dict(id=rid, src=pool[rid]["src"], device=DEVICE[pool[rid]["src"]])
    rA, rfr = stage_A(pool[rid]["video"], zr)
    S["real"].update(A=agg(rA), D=agg(stage_D(zr)), E=agg(stage_E(f"{SV}/t2m2/g4/real_a/clips/{sid}.mp4", zr)))
    # template (gives the LTX first frame): A at frame 0 and over the clip, D
    tid = it["template"]; zt = npz(f"{SV}/t2m2/crops/npz/{tid}.npz")
    tA, tfr = stage_A(pool[tid]["video"], zt)
    k0 = int(np.nonzero(~zt["missing"].astype(bool))[0][0])
    j0 = int(np.argmin(np.abs(np.array([t for t, _ in tfr]) - (zt["pts"][k0] - zt["pts"][0]))))
    tA0, tw0 = roi(gray(tfr[j0][1]), zt["points"][k0])
    S["template"] = dict(id=tid, device=DEVICE[pool[tid]["src"]], A=agg(tA), A0=dict(**stats(tA0), mouth_px=tw0), D=agg(stage_D(zt)))
    # B: first frame png (768), mouth points of the template's first valid sample mapped through the crop box
    x0, y0, s = it["box"]; f = 768 / s
    pB = (zt["points"][k0] - np.array([x0, y0], np.float32)) * f
    gB = gray(cv2.cvtColor(cv2.imread(it["first_frame"]), cv2.COLOR_BGR2RGB)); rB, wB = roi(gB, pB)
    S["B"] = dict(**stats(rB), mouth_px=wB, resize=f)
    sheet = [tA0, rB]
    # generators: C (raw 768 output), D, E
    S["gen"] = {}
    for g in GENS:
        kept = first_kept(g)
        if sid not in kept or not os.path.exists(f"{SV}/a21/{g}/npz/{sid}.npz"):
            continue
        zg = npz(f"{SV}/a21/{g}/npz/{sid}.npz"); fr = decode(kept[sid]["path"]); C = []
        for k in range(min(len(fr), len(zg["points"]))):
            if zg["missing"][k] or not np.isfinite(zg["points"][k]).all():
                continue
            r, w = roi(gray(fr[k][1]), zg["points"][k])
            if r is not None:
                C.append(dict(k=k, **stats(r), mouth_px=w, scale=scale(zg["matrix"][k])))
                if g == "ltx" and sid in sheets and k in (0, len(fr) // 2):
                    sheet.append(r)
        n = len(fr); C0 = [c for c in C if c["k"] == 0]
        # frame-0 vs the PNG it was conditioned on: B and C are on the same 768 grid, compare the ROI directly (K6)
        b_vs_c0 = None
        if C0 and g == "ltx":
            r0, _ = roi(gray(fr[0][1]), pB)
            b_vs_c0 = dict(psnr=float(10 * np.log10(255 ** 2 / max(((r0 - rB) ** 2).mean(), 1e-6))), **{f"c0_{k}": v for k, v in stats(r0).items()})
        Cs = [{k: v for k, v in c.items() if k != "k"} for c in C]
        S["gen"][g] = dict(seed=kept[sid]["seed"], frames=n, C=agg(Cs), C_first10=agg(Cs[: max(1, len(Cs) // 10)]),
                           C_last_half=agg(Cs[len(Cs) // 2:]), D=agg(stage_D(zg)),
                           E=agg(stage_E(f"{SV}/a21/{g}/g5/a/clips/{sid}.mp4", zg)) if os.path.exists(f"{SV}/a21/{g}/g5/a/clips/{sid}.mp4") else {},
                           B_vs_C0=b_vs_c0)
        if g == "ltx" and sid in sheets:
            sheet.append(np.clip(zg["gray96"][len(zg["gray96"]) // 2].astype(np.float32), 0, 255))
    if sid in sheets:
        kr = len(zr["gray96"]) // 2
        if rA:
            sheet.append(roi(gray(rfr[min(kr, len(rfr) - 1)][1]), zr["points"][kr])[0] if np.isfinite(zr["points"][kr]).all() else np.zeros((96, 96)))
        sheet.append(zr["gray96"][kr].astype(np.float32))
        tiles = [cv2.resize(np.clip(t, 0, 255).astype(np.uint8), (192, 192), interpolation=cv2.INTER_NEAREST) for t in sheet if t is not None]
        cv2.imwrite(f"{O}/sheets/{sid}.png", np.concatenate(tiles, 1))
    print(sid, flush=True)

# S2: every pool npz, per source; real heldout30 judge WER per device
per = {}
for pid, p in pool.items():
    fp = f"{SV}/t2m2/crops/npz/{pid}.npz"
    if not os.path.exists(fp):
        continue
    z = npz(fp); ok = ~z["missing"].astype(bool)
    if not ok.any():
        continue
    w = [float(np.linalg.norm(z["points"][k][14] - z["points"][k][8])) for k in np.nonzero(ok)[0]]
    sc = [scale(z["matrix"][k]) for k in np.nonzero(ok)[0]]
    d = agg(stage_D(z))
    per.setdefault(p["src"], []).append(dict(mouth_px=median(w), scale=median(sc), size=f"{int(z['width'])}x{int(z['height'])}", **d))
for src, rs in per.items():
    res["s2"][src] = dict(device=DEVICE[src], n=len(rs), sizes=sorted({r["size"] for r in rs}),
                          **{k: float(median([r[k] for r in rs])) for k in ("mouth_px", "scale", "contrast", "bright", "sharp")})
jr = {r["take_id"]: r for r in jl(f"{SV}/t2m2/g4/real_a/judge.jsonl")}
for dev in ("macbook", "iphone"):
    ids = [sid for sid, S in res["sentences"].items() if S["real"]["device"] == dev and sid in jr]
    res["s2"][f"real_heldout_{dev}"] = dict(n=len(ids), readability=float(np.mean([jr[i]["wer_cap1"] for i in ids])),
                                            pooled=sum(jr[i]["errors"] for i in ids) / max(1, sum(jr[i]["ref_words"] for i in ids)))
json.dump(res, open(f"{O}/audit.json", "w"), indent=1); print("s2 saved", flush=True)
# B': LoRA training clips vs their own source, 10 per source, seeded
json.dump(res, open(f"{O}/audit.json", "w"), indent=1)  # checkpoint after the 30 sentences
rend = [r for p in sorted(glob.glob(f"{SV}/a21/lora/render_[0-9]*.jsonl")) for r in jl(p) if "box" in r and os.path.exists(r.get("video", ""))]
bysrc = {}
for r in rend:
    bysrc.setdefault(pool[r["id"]]["src"], []).append(r)
for src, rs in sorted(bysrc.items()):
    for r in random.Random(20261122).sample(rs, min(5, len(rs))):
        z = npz(f"{SV}/t2m2/crops/npz/{r['id']}.npz"); A, _ = stage_A(pool[r["id"]]["video"], z)
        x0, y0, s = r["box"]; f = 768 / s; fr = decode(r["video"]); Bp = []
        for k in range(min(len(fr), len(z["points"]))):
            if z["missing"][k] or not np.isfinite(z["points"][k]).all():
                continue
            rr, w = roi(gray(fr[k][1]), (z["points"][k] - np.array([x0, y0], np.float32)) * f)
            if rr is not None:
                Bp.append(dict(**stats(rr), mouth_px=w))
        print("bp", r["id"], flush=True); res["lora_train"].append(dict(id=r["id"], src=src, device=DEVICE[src], resize=f, A=agg(A), Bp=agg(Bp)))

json.dump(res, open(f"{O}/audit.json", "w"), indent=1)
print("done", O)
