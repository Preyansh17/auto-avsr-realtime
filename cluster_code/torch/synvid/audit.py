"""Phase 0 audit for semg3 synthetic video. Read-only on /scratch/th3482; writes JSON to argv[1]."""
import cv2, json, os, random, re, sys, statistics as st
import numpy as np

ROLES = "/scratch/th3482/Dysarthric_ASR/data/patients/splits/LATEST_combined/roles"
SESS = {
    "s3": "/scratch/th3482/Dysarthric_ASR/data/patients/semg3/sessions/2026-10-15_w50s350",
    "s3ov": "/scratch/th3482/Dysarthric_ASR/data/patients/semg3/sessions/2026-10-22_openvocab-v3.3",
}
out = {}


def load(role):
    return [json.loads(l) for l in open(f"{ROLES}/{role}.jsonl")]


def words(t):
    t = t.lower().replace("-", " ")
    t = re.sub(r"[^a-z0-9' ]", " ", t)
    return t.split()


def q(xs):
    xs = sorted(xs)
    p = lambda f: xs[min(len(xs) - 1, int(round(f * (len(xs) - 1))))]
    return dict(n=len(xs), min=xs[0], p10=p(.1), p25=p(.25), median=p(.5), mean=sum(xs) / len(xs),
                p75=p(.75), p90=p(.9), max=xs[-1])


# --- 0.4 word counts
wc = {}
for r in ["s3_train", "s3_val", "s3_test", "s3_oov", "s3ov_train", "s3ov_val", "s3ov_test", "s3_rainbow"]:
    rows = load(r)
    wc[r] = dict(rows=len(rows), words=sum(len(words(x["transcript"])) for x in rows))
out["word_counts"] = wc

# --- manifest maps
man = {}
import glob
for k, d in SESS.items():
    m = {}
    if os.path.exists(f"{d}/manifest.jsonl"):
        for l in open(f"{d}/manifest.jsonl"):
            x = json.loads(l)
            if x.get("take_id"):
                m.setdefault(x["take_id"], []).append(x)
    else:  # no manifest: map raw/<text>_<pos>-<N>_repeatK_<date>_<HHMMSS>.mp4 -> p<pos:03d>_<HHMMSS>
        for p in glob.glob(f"{d}/raw/*.mp4"):
            mm = re.search(r"_(\d+)-\d+_repeat\d+_\d{8}_(\d{6})\.mp4$", p)
            if mm:
                tid = f"p{int(mm.group(1)):03d}_{mm.group(2)}"
                m.setdefault(tid, []).append({"raw_mp4": os.path.relpath(p, d)})
    man[k] = m

# --- 0.2 raw coverage
cov = {}
train_info = []
for role, sk in [("s3_train", "s3"), ("s3ov_train", "s3ov")]:
    rows = load(role)
    n_raw = n_norm = n_crop = 0
    res, fps, mism = {}, {}, []
    for x in rows:
        tid = x["take_id"]
        ents = man[sk].get(tid, [])
        raw = os.path.join(SESS[sk], ents[0]["raw_mp4"]) if ents else None
        norm = os.path.join(SESS[sk], "processed/v1/_normalized_25p", tid + ".mp4")
        has_raw = bool(raw and os.path.exists(raw))
        n_raw += has_raw
        n_norm += os.path.exists(norm)
        n_crop += os.path.exists(x["video_path"])
        info = dict(take_id=tid, words=len(words(x["transcript"])), crop_frames=x["frame_count"], raw=raw, norm=norm,
                    crop=x["video_path"], text=x["transcript"])
        if has_raw:
            c = cv2.VideoCapture(raw)
            w, h, f, n = int(c.get(3)), int(c.get(4)), c.get(5), int(c.get(7))
            c.release()
            res[f"{w}x{h}"] = res.get(f"{w}x{h}", 0) + 1
            fps[round(f, 2)] = fps.get(round(f, 2), 0) + 1
            info.update(raw_fps=f, raw_frames=n, raw_dur=n / f if f else None)
            if f and abs(n / f - x["frame_count"] / 25) > 0.2:
                mism.append((tid, round(n / f, 2), x["frame_count"] / 25))
        if os.path.exists(norm):
            c = cv2.VideoCapture(norm)
            info.update(norm_wh=f"{int(c.get(3))}x{int(c.get(4))}", norm_fps=c.get(5), norm_frames=int(c.get(7)))
            c.release()
        if role == "s3_train":
            train_info.append(info)
    cov[role] = dict(rows=len(rows), with_manifest=sum(1 for x in rows if x["take_id"] in man[sk]),
                     raw_exists=n_raw, norm25_exists=n_norm, crop_exists=n_crop, raw_resolution=res, raw_fps=fps,
                     raw_vs_crop_duration_mismatch_gt_0p2s=len(mism), mismatch_examples=mism[:5])
out["coverage"] = cov
out["norm25"] = dict(
    wh=sorted({i.get("norm_wh") for i in train_info if i.get("norm_wh")}),
    fps=sorted({round(i["norm_fps"], 2) for i in train_info if i.get("norm_fps")}),
    frames_eq_crop=sum(1 for i in train_info if i.get("norm_frames") == i["crop_frames"]),
)

# --- 0.3 durations (all rows)
dur = [i["crop_frames"] / 25 for i in train_info]
spw = [i["crop_frames"] / 25 / i["words"] for i in train_info]
out["duration_s"] = q(dur)
out["sec_per_word_total"] = q(spw)
out["words_per_clip"] = q([i["words"] for i in train_info])


# --- active-span proxy from mouth crops (all rows): frame-difference energy on the 96x96 ROI
def motion(path):
    c = cv2.VideoCapture(path)
    prev, e = None, []
    while True:
        ok, f = c.read()
        if not ok:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        g = g[24:84, 16:80]  # central mouth region
        if prev is not None:
            e.append(float(np.mean(np.abs(g - prev))))
        prev = g
    c.release()
    if len(e) < 5:
        return None
    e = np.convolve(np.array(e), np.ones(5) / 5, mode="same")
    lo, hi = np.percentile(e, 10), np.percentile(e, 95)
    act = np.where(e > lo + 0.3 * (hi - lo))[0]
    if len(act) == 0:
        return None
    return (act[-1] - act[0] + 2) / 25.0, int(act[0]), int(act[-1]) + 1, len(e) + 1


act, aspw, lead, tail = [], [], [], []
for i in train_info:
    m = motion(i["crop"])
    if m:
        a, s, t, n = m
        act.append(a)
        aspw.append(a / i["words"])
        lead.append(s / 25)
        tail.append((n - t) / 25)
out["active_proxy"] = dict(n=len(act), active_s=q(act), active_sec_per_word=q(aspw), lead_in_s=q(lead), tail_s=q(tail))

# --- face height on 30 sampled raw clips (Haar frontal face, 5 frames each)
casc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
rng = random.Random(0)
sample = rng.sample([i for i in train_info if i.get("raw_frames")], 30)
fh, fw, miss = [], [], 0
per = []
for i in sample:
    c = cv2.VideoCapture(i["raw"])
    n = i["raw_frames"]
    hs = []
    for k in range(5):
        c.set(cv2.CAP_PROP_POS_FRAMES, int((k + 0.5) * n / 5))
        ok, f = c.read()
        if not ok:
            continue
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        s = 0.5
        gs = cv2.resize(g, None, fx=s, fy=s)
        d = casc.detectMultiScale(gs, 1.1, 6, minSize=(60, 60))
        if len(d):
            x, y, w, h = max(d, key=lambda b: b[2] * b[3])
            hs.append((h / s, w / s, (x + w / 2) / s, (y + h / 2) / s))
    c.release()
    if hs:
        h = st.median(v[0] for v in hs)
        fh.append(h)
        fw.append(st.median(v[1] for v in hs))
        per.append(dict(take_id=i["take_id"], face_h=round(h), cx=round(hs[0][2]), cy=round(hs[0][3])))
    else:
        miss += 1
out["face"] = dict(sampled=30, detected=len(fh), missed=miss, haar_box_height_px=q(fh) if fh else None,
                   haar_box_width_px=q(fw) if fw else None, examples=per[:8])
json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
