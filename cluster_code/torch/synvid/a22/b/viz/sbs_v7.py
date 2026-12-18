# Animated side-by-side: real mouth crop | V7 mouth crop (seed 1), same sentences, synced from frame 0, 25 fps.
# Rows = sentences. Shorter clip holds its last frame. Writes a GIF (no audio).
import json, sys, cv2, numpy as np
from PIL import Image
SV = "/scratch/pa2753/synvid"; sids = sys.argv[1].split(","); out = sys.argv[2]; P = 192
rows = {json.loads(l)["sid"]: json.loads(l) for l in open(f"{SV}/t2m2/g4/real_a/rows.jsonl")}
def real(sid):
    c = cv2.VideoCapture(rows[sid]["video_path"]); fs = []
    while True:
        ok, f = c.read()
        if not ok: break
        fs.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    return fs
def v7(sid):
    v = np.load(f"{SV}/a24/v/v7_s1/npz/{sid}.npz", allow_pickle=True)["gray96"]; return [np.asarray(x).astype(np.uint8) for x in v]
def lab(img, t):
    img = cv2.cvtColor(cv2.resize(img, (P, P), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2RGB)
    cv2.rectangle(img, (0, 0), (P, 20), (0, 0, 0), -1); cv2.putText(img, t, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA); return img
clips = [(sid, real(sid), v7(sid)) for sid in sids]
n = max(max(len(r), len(v)) for _, r, v in clips); info = {s: (len(r), len(v), rows[s]["transcript"]) for s, r, v in clips}
frames = []
for i in range(0, n, 2):  # 12.5 fps in the GIF to keep it small (80 ms per frame = real time)
    grid = []
    for sid, r, v in clips:
        a = lab(r[min(i, len(r) - 1)], f"real {sid}"); b = lab(v[min(i, len(v) - 1)], f"V7 {sid}")
        grid.append(np.hstack([a, np.full((P, 4, 3), 255, np.uint8), b]))
    frames.append(Image.fromarray(np.vstack([np.vstack([g, np.full((4, g.shape[1], 3), 255, np.uint8)]) for g in grid])[:-4]))
frames[0].save(out, save_all=True, append_images=frames[1:], duration=80, loop=0, optimize=True)
print(json.dumps({"frames": len(frames), "clips": {s: x[:2] for s, x in info.items()}}))
