# Side-by-side: in-home first frame (C1) vs MacBook first frame (C4), generated frames, and devcrop mouth crops. Stats printed.
import json, sys, cv2, numpy as np
SV = "/scratch/pa2753/synvid"; sid = sys.argv[1]; out = sys.argv[2]
it_h = {json.loads(l)["sid"]: json.loads(l) for l in open(f"{SV}/a22/c1/items_h/items.jsonl")}[sid]
gate = [json.loads(l) for l in open(f"{SV}/a21/gate/items.jsonl")] if __import__("os").path.exists(f"{SV}/a21/gate/items.jsonl") else []
it_m = {g["sid"]: g for g in gate}.get(sid, {})
ff_h = cv2.imread(it_h["first_frame"]); ff_m = cv2.imread(it_m.get("first_frame", f"{SV}/a21/gate/frames/{sid}.png"))
def frames(p, k=3):
    c = cv2.VideoCapture(p); n = int(c.get(cv2.CAP_PROP_FRAME_COUNT)); fs = []
    for i in np.linspace(0, n - 1, k + 2)[1:-1].astype(int):
        c.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, f = c.read(); fs.append(f)
    return fs
gh = frames(f"{SV}/a22/c1/h_s1/raw/{sid}_s1.mp4"); gm = frames(f"{SV}/a24/c/c4_s1/raw/{sid}_s1.mp4")
def crops(p):
    z = np.load(p, allow_pickle=True); k = [x for x in z.files if "gray" in x or x == "video"]
    v = z[k[0]] if k else z[z.files[0]]; v = np.asarray(v); n = len(v)
    return [cv2.cvtColor(np.asarray(v[i]).astype(np.uint8), cv2.COLOR_GRAY2BGR) for i in (n // 4, n // 2, 3 * n // 4)], z.files
ch, kh = crops(f"{SV}/a22/c1/h_s1/npz/{sid}.npz"); cm, km = crops(f"{SV}/a24/c/c4_s1/npz/{sid}.npz")
S = 300
def sq(img): return cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA)
def lab(img, t):
    img = img.copy(); cv2.rectangle(img, (0, 0), (S, 26), (0, 0, 0), -1)
    cv2.putText(img, t, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA); return img
row = lambda imgs, ts: np.hstack([lab(sq(i), t) for i, t in zip(imgs, ts)])
top = row([ff_h] + gh + [ch[1]], ["in-home first frame", "C1 gen 25%", "C1 gen 50%", "C1 gen 75%", "C1 mouth crop"])
bot = row([ff_m] + gm + [cm[1]], ["MacBook first frame", "C4 gen 25%", "C4 gen 50%", "C4 gen 75%", "C4 mouth crop"])
cv2.imwrite(out, np.vstack([top, np.full((8, top.shape[1], 3), 255, np.uint8), bot]))
st = lambda im: (float(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).mean()), float(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).std()))
print(json.dumps({"sid": sid, "text_words": it_h["words"], "home_template_date": it_h.get("template_date"), "home_face_ratio": it_h.get("face_ratio"),
  "home_box": it_h.get("box"), "home_mouth_xy": it_h.get("mouth_xy"), "home_src": it_h.get("src_size"), "mac_item_keys": sorted(it_m)[:12],
  "mac_face_ratio": it_m.get("face_ratio"), "mac_src": it_m.get("src_size"), "mac_box": it_m.get("box"), "mac_mouth_xy": it_m.get("mouth_xy"),
  "first_frame_shapes": [ff_h.shape, ff_m.shape], "crop_mean_sd_home": st(ch[1]), "crop_mean_sd_mac": st(cm[1]), "npz_keys": kh}))
