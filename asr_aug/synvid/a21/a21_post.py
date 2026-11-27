"""A21 gate G5 post-processing (README A21). usr2 env. usage: a21_post.py <gen_dir> {manifest|rows|verdict}
  manifest  first label-verified attempt per sentence -> <gen_dir>/devcrop_manifest.jsonl (then run devcrop into <gen_dir>/npz)
  rows      devcrop npz -> 96x96 crop mp4 + <gen_dir>/g5/a/rows.jsonl (judge + g4.py score read these); links real_a, apnet.pth
  verdict   g4_report.json (set a) + yield -> <gen_dir>/g5/verdict.json
  train ARM step-3 screen: label-verified, valid devcrop npz -> a21/man/<ARM>.jsonl (extra-train rows) + <gen_dir>/train_report.json
valid = devcrop npz exists and missing-frame fraction <= 0.05. validity = valid / label-verified clips."""
import json, os, subprocess, sys
import numpy as np

SV = "/scratch/pa2753/synvid"; FFMPEG = f"{SV}/envs/latentsync/bin/ffmpeg"; G, CMD = sys.argv[1], sys.argv[2]
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
items = jl(os.environ.get("A21_ITEMS", f"{SV}/a21/gate") + "/items.jsonl")


def kept():
    ok = {}
    for r in sorted(jl(f"{G}/check.jsonl"), key=lambda r: r["seed"]):
        if r["ok"]:
            ok.setdefault(r["sid"], r)
    return ok


if CMD == "manifest":
    k = kept()
    open(f"{G}/devcrop_manifest.jsonl", "w").write("".join(json.dumps(dict(id=s, video=r["path"])) + "\n" for s, r in sorted(k.items())))
    print(json.dumps(dict(kept=len(k), sentences=len(items))))
elif CMD == "rows":
    k = kept(); A = f"{G}/g5/a"; os.makedirs(f"{A}/clips", exist_ok=True); rows = []
    for it in items:
        if it["sid"] not in k:
            continue
        npz = f"{G}/npz/{it['sid']}.npz"; mp4 = f"{A}/clips/{it['sid']}.mp4"; valid = False; frames = 0
        if os.path.exists(npz):
            with np.load(npz, allow_pickle=True) as z:
                fr = np.clip(np.rint(z["gray96"].astype(np.float32)), 0, 255).astype(np.uint8); miss = float(z["missing"].astype(bool).mean())
            frames = len(fr); valid = bool(frames > 0 and miss <= 0.05)
            subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "96x96", "-r", "25", "-i", "-",
                            "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", mp4], input=np.repeat(fr[..., None], 3, -1).tobytes(), check=True)
        if frames:
            rows.append(dict(sid=it["sid"], take_id=it["sid"], video_path=mp4, npz_path=npz, transcript=it["text"], words=it["words"],
                             frames=frames, valid=valid, seed=k[it["sid"]]["seed"]))
    open(f"{A}/rows.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows))
    for n in ("real_a", "apnet.pth"):
        if not os.path.lexists(f"{G}/g5/{n}"):
            os.symlink(f"{SV}/t2m2/g4/{n}", f"{G}/g5/{n}")
    print(json.dumps(dict(kept=len(k), rows=len(rows), valid=sum(r["valid"] for r in rows))))
elif CMD == "train":
    k = kept(); out, drop = [], []
    for it in items:
        if it["sid"] not in k:
            continue
        npz = f"{G}/npz/{it['sid']}.npz"
        if not os.path.exists(npz):
            drop.append(it["sid"]); continue
        with np.load(npz, allow_pickle=True) as z:
            miss = float(z["missing"].astype(bool).mean()); n = len(z["gray96"])
        if n == 0 or miss > 0.05:
            drop.append(it["sid"]); continue
        out.append(dict(id=it["sid"], take_id=it["sid"], rel_path=it["sid"] + ".npz", domain=sys.argv[3], raw_sentence=it["text"],
                        transcript=it["text"], norm=it["text"], video_path=npz))
    open(f"{SV}/a21/man/{sys.argv[3]}.jsonl", "w").write("".join(json.dumps(x) + "\n" for x in out))
    rep = dict(sentences=len(items), label_verified=len(k), kept=len(out), dropped_crop=drop)
    json.dump(rep, open(f"{G}/train_report.json", "w"), indent=1); print(json.dumps(rep))
else:
    rep = json.load(open(f"{G}/g5/g4_report.json")); a = rep["sets"]["a"]; real = rep["sets"].get("real_a", {})
    chk = jl(f"{G}/check.jsonl"); k = kept(); n_rows = a["n"]
    validity = sum(r["valid"] for r in jl(f"{G}/g5/a/rows.jsonl")) / max(len(k), 1)
    v = dict(sentences=len(items), attempts=len(chk), label_verified=len(k), yield_sentences=round(len(k) / len(items), 3),
             yield_attempts=round(sum(r["ok"] for r in chk) / max(len(chk), 1), 3), judged=a["judged"], validity=round(validity, 3),
             readability=round(a["readability"], 4), pooled_wer=round(a["pooled_wer"], 4), wer0=round(a["wer0"], 3),
             real_readability=round(real.get("readability", float("nan")), 4), sharp=round(a["sharp"], 3), likeness=a["likeness"],
             like_ok=a["like_ok"], band=rep["band"])
    v["checks"] = dict(yield_ok=len(k) >= len(items) / 2, validity=validity >= 0.98, readability=a["readability"] <= 0.372,
                       sharp=a["sharp"] >= 0.7, likeness=bool(a["like_ok"]))
    v["kill"] = bool(a["readability"] > 0.6)
    v["screen_entry"] = bool(v["checks"]["yield_ok"] and v["checks"]["validity"] and v["checks"]["readability"])
    v["G5"] = "PASS" if all(v["checks"].values()) else "FAIL"
    json.dump(v, open(f"{G}/g5/verdict.json", "w"), indent=1); print(json.dumps(v, indent=1))
