"""A24 item variants (PLAN.md 7.3 S5, 7.5 K7): one change vs a base gate items dir. usr2 env (numpy, PIL), CPU.
usage: s5_items.py <base_items_dir> <variant> <out_dir>
  artic    prompt: "at a calm, natural pace" -> "with large, clearly visible mouth movements, articulating every word"
  detail   prompt: + "Sharp focus, high detail, natural contrast." after the mouth sentence
  minimal  prompt: only 'The person says: "<sentence>"'
  guide    K7: two open-mouth frames of the same template clip (largest inner-lip aperture in its first and second half),
           cropped with the same box as the first frame, as soft keyframes at ~1/3 and ~2/3 of the clip (multiples of 8);
           strength from env GUIDE_STRENGTH (default 0.3).
  endsil   7.16: real-like length and a silent end. frames_8k1 = 8*ceil(25*(0.12 + 0.39*words + 0.8)/8)+1 (real median lead,
           s/word, tail); a closed-mouth frame of the template clip (smallest inner-lip aperture in its last 0.8 s, else
           in the whole clip; final 3 frames excluded, ffmpeg cannot seek to them; same crop box as the first frame) as soft keyframe at the planned end of speech
           8*ceil(25*(0.12 + 0.39*words)/8) and at the last frame; strength GUIDE_STRENGTH; prompt + "After the sentence,
           the person stops talking and keeps the lips closed." """
import json, os, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image

SV = Path("/scratch/pa2753/synvid"); FFMPEG = str(SV / "envs/latentsync/bin/ffmpeg")
base, var, out = Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3]).resolve(); out.mkdir(parents=True, exist_ok=True)
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
items = jl(base / "items.jsonl"); prep = json.load(open(base / "prep.json"))
pool = {r["id"]: r for r in jl(SV / "t2m2/pool/pool.jsonl")}
CALM = "speaking clearly at a calm, natural pace"
for it in items:
    q = it["prompt"].split('The person says: "')[1].split('"')[0]
    if var == "artic":
        assert CALM in it["prompt"]; it["prompt"] = it["prompt"].replace(CALM, "speaking clearly with large, clearly visible mouth movements, articulating every word")
    elif var == "detail":
        k = "the mouth is fully visible."; assert k in it["prompt"]; it["prompt"] = it["prompt"].replace(k, k + " Sharp focus, high detail, natural contrast.")
    elif var == "minimal":
        it["prompt"] = f'The person says: "{q}"'
    elif var == "guide":
        s = float(os.environ.get("GUIDE_STRENGTH", "0.3")); (out / "guides").mkdir(exist_ok=True)
        z = np.load(SV / f"t2m2/crops/npz/{it['template']}.npz", allow_pickle=True)
        ap = np.where(z["missing"].astype(bool), -1, np.nan_to_num(z["aperture"], nan=-1.0)); n = len(ap); h = n // 2
        ks = [int(np.argmax(ap[:h])), h + int(np.argmax(ap[h:]))]
        x0, y0, side = it["box"]; F = it["frames_8k1"]; idx = [max(8, 8 * round(F / 3 / 8)), max(16, 8 * round(2 * F / 3 / 8))]
        it["guides"] = []
        for j, (k, fi) in enumerate(zip(ks, idx)):
            t = float(z["pts"][k] - z["pts"][0]); raw = out / "guides" / f"{it['sid']}_{j}.raw.png"; png = out / "guides" / f"{it['sid']}_{j}.png"
            subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-ss", f"{t:.3f}", "-i", pool[it["template"]]["video"], "-frames:v", "1", str(raw)], check=True)
            Image.open(raw).convert("RGB").crop((x0, y0, x0 + side, y0 + side)).resize((768, 768), Image.LANCZOS).save(png); raw.unlink()
            it["guides"].append([str(png), min(fi, F - 1), s])
    elif var == "endsil":
        s = float(os.environ.get("GUIDE_STRENGTH", "0.6")); (out / "guides").mkdir(exist_ok=True)
        w = it["words"]; F = 8 * int(np.ceil(25 * (0.12 + 0.39 * w + 0.8) / 8)) + 1; e = 8 * int(np.ceil(25 * (0.12 + 0.39 * w) / 8))
        assert e <= F - 9, (it["sid"], e, F)
        z = np.load(SV / f"t2m2/crops/npz/{it['template']}.npz", allow_pickle=True)
        ap = np.where(z["missing"].astype(bool), np.inf, np.nan_to_num(z["aperture"], nan=np.inf)); n = len(ap)
        tl = ap[max(0, n - 20):n - 3]; k = (max(0, n - 20) + int(np.argmin(tl))) if np.isfinite(tl).any() else int(np.argmin(ap[:n - 3]))
        x0, y0, side = it["box"]; t = float(z["pts"][k] - z["pts"][0])
        raw = out / "guides" / f"{it['sid']}_c.raw.png"; png = out / "guides" / f"{it['sid']}_c.png"
        subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-ss", f"{t:.3f}", "-i", pool[it["template"]]["video"], "-frames:v", "1", str(raw)], check=True)
        Image.open(raw).convert("RGB").crop((x0, y0, x0 + side, y0 + side)).resize((768, 768), Image.LANCZOS).save(png); raw.unlink()
        k_says = f'The person says: "{q}"'; assert k_says in it["prompt"]
        it["prompt"] = it["prompt"].replace(k_says, k_says + " After the sentence, the person stops talking and keeps the lips closed.")
        it.update(frames_8k1=F, frames_4k1=F, guides=[[str(png), e, s], [str(png), F - 1, s]], closed_frame=k, closed_ap=float(ap[k]))
    else:
        raise SystemExit(f"unknown variant {var}")
(out / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items))
prep.update(variant=var, base=str(base)); (out / "prep.json").write_text(json.dumps(prep, indent=1) + "\n")
print(json.dumps(dict(variant=var, n=len(items), example=items[0]["prompt"][:200], guides=items[0].get("guides"))))
