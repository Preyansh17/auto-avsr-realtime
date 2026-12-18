# Side-by-side: real clip vs V7 generated clip of the same sentence (frames 0/25/50/75 % + devcrop mouth crop). Counts only printed.
import json, sys, cv2, numpy as np
SV = "/scratch/pa2753/synvid"; sid = sys.argv[1]; out = sys.argv[2]
real = {json.loads(l)["sid"]: json.loads(l) for l in open(f"{SV}/t2m2/g4/real_a/rows.jsonl")}[sid]
def frames(p):
    c = cv2.VideoCapture(p); n = int(c.get(cv2.CAP_PROP_FRAME_COUNT)); fs = []
    for i in [0] + list(np.linspace(0, n - 1, 5)[1:-1].astype(int)):
        c.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, f = c.read(); fs.append(f)
    return fs, n, c.get(cv2.CAP_PROP_FPS)
def crop(p):
    v = np.load(p, allow_pickle=True)["gray96"]; return cv2.cvtColor(np.asarray(v[len(v) // 2]).astype(np.uint8), cv2.COLOR_GRAY2BGR)
fr, nr, fpr = frames(real["video_path"]); fv, nv, fpv = frames(f"{SV}/a24/v/v7_s1/raw/{sid}_s1.mp4")
cr = crop(real["npz_path"]); cv_ = crop(f"{SV}/a24/v/v7_s1/npz/{sid}.npz")
S = 300
def sq(img):  # centre-crop to square, then resize
    h, w = img.shape[:2]; m = min(h, w); y, x = (h - m) // 2, (w - m) // 2
    return cv2.resize(img[y:y + m, x:x + m], (S, S), interpolation=cv2.INTER_AREA)
def lab(img, t):
    img = img.copy(); cv2.rectangle(img, (0, 0), (S, 26), (0, 0, 0), -1)
    cv2.putText(img, t, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA); return img
row = lambda imgs, ts: np.hstack([lab(sq(i), t) for i, t in zip(imgs, ts)])
top = row(fr + [cr], ["real first frame", "real 25%", "real 50%", "real 75%", "real mouth crop"])
bot = row(fv + [cv_], ["V7 first frame", "V7 25%", "V7 50%", "V7 75%", "V7 mouth crop"])
cv2.imwrite(out, np.vstack([top, np.full((8, top.shape[1], 3), 255, np.uint8), bot]))
print(json.dumps({"sid": sid, "real_npz": real["npz_path"].split("/")[-1], "real_frames": nr, "real_fps": fpr, "v7_frames": nv, "v7_fps": fpv,
                  "real_shape": fr[0].shape, "v7_shape": fv[0].shape}))
