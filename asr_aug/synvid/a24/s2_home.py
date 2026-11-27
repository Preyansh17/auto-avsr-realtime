"""PLAN 7.6 S2 add-on (2026-11-25): add the in-home test clips to the per-device quality audit.

Same crop metrics as audit.py S2 (devcrop grey 96 -> centre 88: contrast = grey std, brightness = mean, sharp = Laplacian
variance; mouth px = native mouth width from devcrop points 8-14; scale = devcrop affine scale), on the 193 in-home crops
(Tianyu's devcrop_inhome_20261108_v1, same devcrop format, read-only). Plus container stats from ffprobe (no decoding) on
up to 20 source videos per source (first 20 by id): resolution, fps, codec profile, bitrate.
Rows for s3 / s3ov / v34 / real are re-read from a24/audit/audit.json (not recomputed). Output a24/audit/s2_home.json.
"""
import json, os, subprocess
from statistics import median
import numpy as np
import cv2

SV = "/scratch/pa2753/synvid"; O = f"{SV}/a24/audit"
ROLE = "/scratch/th3482/Dysarthric_ASR/data/patients/splits/semg3_rcv_20261109_v1/roles/dc_home_all.jsonl"
FP = "/scratch/pa2753/envs/mfa/bin/ffprobe"
K = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]


def stats(g):
    return dict(contrast=float(g.std()), bright=float(g.mean()), sharp=float(cv2.filter2D(g, cv2.CV_32F, K)[1:-1, 1:-1].var()))


def scale(m):
    return float(np.sqrt(abs(np.linalg.det(m[:, :2].astype(np.float64)))))


def crop_row(path):
    z = np.load(path, allow_pickle=True); ok = ~z["missing"].astype(bool)
    if not ok.any():
        return None
    idx = np.nonzero(ok)[0]
    d = [stats(z["gray96"][k].astype(np.float32)[4:92, 4:92]) for k in idx]
    return dict(mouth_px=median(float(np.linalg.norm(z["points"][k][14] - z["points"][k][8])) for k in idx),
                scale=median(scale(z["matrix"][k]) for k in idx), size=f"{int(z['width'])}x{int(z['height'])}",
                **{m: median(r[m] for r in d) for m in ("contrast", "bright", "sharp")})


def probe(path):
    out = subprocess.run([FP, "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,avg_frame_rate,profile,bit_rate:format=bit_rate", "-of", "json", path],
                         capture_output=True, text=True).stdout
    j = json.loads(out or "{}"); s = (j.get("streams") or [{}])[0]
    num, den = (s.get("avg_frame_rate") or "0/1").split("/")
    br = s.get("bit_rate") or j.get("format", {}).get("bit_rate")
    return dict(res=f"{s.get('width')}x{s.get('height')}", fps=round(float(num) / max(float(den), 1), 2),
                profile=s.get("profile"), mbps=float(br) / 1e6 if br else None)


def probe_summary(paths):
    rows = [probe(p) for p in sorted(paths)[:20] if p and os.path.exists(p)]
    if not rows:
        return {}
    return dict(n_probed=len(rows), res=sorted({r["res"] for r in rows}), profile=sorted({str(r["profile"]) for r in rows}),
                fps_median=median(r["fps"] for r in rows),
                mbps_median=median(r["mbps"] for r in rows if r["mbps"]),
                mbps_range=[min(r["mbps"] for r in rows if r["mbps"]), max(r["mbps"] for r in rows if r["mbps"])])


res = {}
audit = json.load(open(f"{O}/audit.json"))["s2"]
pool = jl(f"{SV}/t2m2/pool/pool.jsonl")
for src in ("s3", "s3ov", "v34", "real"):
    res[src] = dict({k: audit[src][k] for k in ("device", "n", "mouth_px", "scale", "contrast", "bright", "sharp")},
                    **probe_summary([p["video"] for p in pool if p["src"] == src]))
home = jl(ROLE); rows = [r for r in (crop_row(h["video_path"]) for h in home) if r]
res["inhome"] = dict(device="iphone17pro_home", n=len(rows), sizes=sorted({r["size"] for r in rows}),
                     **{m: float(median(r[m] for r in rows)) for m in ("mouth_px", "scale", "contrast", "bright", "sharp")},
                     **{f"{m}_p10_p90": [float(np.percentile([r[m] for r in rows], q)) for q in (10, 90)]
                        for m in ("mouth_px", "contrast", "bright", "sharp")},
                     **probe_summary([h["source_video"] for h in home]))
json.dump(res, open(f"{O}/s2_home.json", "w"), indent=1)
print(f"{'source':7} {'n':>4} {'mouth px':>8} {'scale':>5} {'contrast':>8} {'bright':>6} {'sharp':>6} | file: res, fps, profile, Mbps")
for s, r in res.items():
    print(f"{s:7} {r['n']:4d} {r['mouth_px']:8.0f} {r['scale']:5.2f} {r['contrast']:8.1f} {r['bright']:6.0f} {r['sharp']:6.0f} | "
          f"{r.get('res')} {r.get('fps_median')} {r.get('profile')} {r.get('mbps_median', 0):.1f} {r.get('mbps_range')}")
print("inhome p10-p90:", {k: [round(x, 1) for x in v] for k, v in res["inhome"].items() if k.endswith("p10_p90")})
