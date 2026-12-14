"""PLAN 7.26 G1 (S8c): the S8b iPhone LoRA training set (a24/s8/dataset_iphone.jsonl, 359 clips: real 70 + v34 289) re-cut
with the corrected mouth rule. Per clip, everything is copied from its original render record (a21/lora/render_*.jsonl or
a24/s8/render_*.jsonl: frame count F, square side s, caption, source video) except the square position: true mouth = median
over valid devcrop frames of inv(M)(C - t), C = npz["center"]; square placed so the mouth lands at the C4 position TARGET
(a22/c1o/items_prep.json, 0.7227 / 0.609), clamped inside the camera frame (no padding). 7.26a: every clip is 1080x1920 with
side 1080 = W, so x0 stays 0 and only y moves (x stays at the S8b value ~0.53-0.56; g1x_items.py moves x on the inference
side instead). ffmpeg video only (the vidonly LoRA
uses no audio): fps=25, crop, scale 768 lanczos, F frames, libx264 crf 16 yuv420p (as s8_data render).
  render SH NSH  -> a26/s8c/clips/<id>.mp4, render_<SH>.jsonl              [CPU]
  dataset        -> a26/s8c/dataset_s8c.jsonl (video, caption; same order as dataset_iphone) + data_report.json
                    (achieved mouth position per source, old vs new) + frame-count check (ffprobe, every clip == F; exit 4)
                    + leak check (exit 3 on any hit)
Leak check: no clip in test57 / in-home / val43 / heldout-role pool clips; no normalised text in B70, in-home, test57, val65,
OOV50, s3ov_test53, s3_test30. Counts only."""
import collections, glob, json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SV = "/scratch/pa2753/synvid"; O = f"{SV}/a26/s8c"; FF = f"{SV}/envs/latentsync/bin/ffmpeg"; FP = f"{SV}/envs/latentsync/bin/ffprobe"
os.makedirs(f"{O}/clips", exist_ok=True)
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []
norm = lambda t: " ".join(re.sub(r"[^a-z' ]", " ", (t or "").lower().replace("-", " ")).split())
cid = lambda r: os.path.basename(r["video"])[:-4]
DS = jl(f"{SV}/a24/s8/dataset_iphone.jsonl"); assert len(DS) == 359, len(DS)
REC = {r["id"]: r for f in sorted(glob.glob(f"{SV}/a21/lora/render_*.jsonl")) + sorted(glob.glob(f"{SV}/a24/s8/render_*.jsonl"))
       if re.fullmatch(r"render_\d+\.jsonl", os.path.basename(f)) for r in jl(f) if "video" in r}
POOL = {x["id"]: x for x in jl(f"{SV}/t2m2/pool/pool.jsonl")}
TX, TY = json.load(open(f"{SV}/a22/c1o/items_prep.json"))["target"]


def mouth(npz):
    d = np.load(npz, allow_pickle=True); ok = np.nonzero(~d["missing"].astype(bool))[0]
    M = d["matrix"][ok].astype(np.float64); C = d["center"][ok].astype(np.float64)
    true = np.median(np.array([np.linalg.solve(m[:, :2], c - m[:, 2]) for m, c in zip(M, C)]), 0)
    bug = np.median(np.array([np.linalg.solve(m[:, :2], np.array([48.0, 48.0]) - m[:, 2]) for m in M]), 0)
    return true, bug, int(d["width"]), int(d["height"])


cmd = sys.argv[1]
if cmd == "render":
    sh, nsh = map(int, sys.argv[2:4])
    with open(f"{O}/render_{sh}.jsonl", "a") as fo:
        for i, r in enumerate(DS):
            k = cid(r); out = f"{O}/clips/{k}.mp4"
            if i % nsh != sh or os.path.exists(out): continue
            o = REC[k]; x = POOL[k]; F = int(o["frames"]); ox0, oy0, s = o["box"]
            (mx, my), bug, W, H = mouth(f"{SV}/t2m2/crops/npz/{k}.npz"); assert [W, H] == list(o["src_size"]), (k, W, H)
            x0 = int(round(min(max(mx - TX * s, 0), W - s))); y0 = int(round(min(max(my - TY * s, 0), H - s)))
            subprocess.run([FF, "-loglevel", "error", "-y", "-i", x["video"], "-map", "0:v:0", "-an",
                            "-vf", f"fps=25,crop={s}:{s}:{x0}:{y0},scale=768:768:flags=lanczos", "-frames:v", str(F),
                            "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", out + ".tmp.mp4"], check=True)
            os.replace(out + ".tmp.mp4", out)
            fo.write(json.dumps(dict(id=k, video=out, frames=F, box=[x0, y0, s], old_box=[ox0, oy0, s], src_size=[W, H],
                                     mouth_rel=[round((mx - x0) / s, 4), round((my - y0) / s, 4)],
                                     old_mouth_rel=[round((mx - ox0) / s, 4), round((my - oy0) / s, 4)])) + "\n"); fo.flush()
elif cmd == "dataset":
    rr = {r["id"]: r for f in sorted(glob.glob(f"{O}/render_*.jsonl")) for r in jl(f) if os.path.exists(r["video"])}
    miss = [cid(r) for r in DS if cid(r) not in rr]; assert not miss, f"{len(miss)} clips not rendered"
    # frame-count check: -frames:v F silently gives fewer frames if the source is short; every clip must have exactly F
    nf = lambda k: int(subprocess.run([FP, "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=nb_read_frames",
                                       "-of", "csv=p=0", rr[k]["video"]], capture_output=True, text=True, check=True).stdout.strip())
    with ThreadPoolExecutor(16) as ex: got = dict(zip(rr, ex.map(nf, list(rr))))
    short = sorted(k for k in rr if got[k] != int(rr[k]["frames"]))
    rep = dict(n=len(rr), target=[TX, TY], frames_mismatch=len(short), by_src={})
    for src in ("real", "v34"):
        ks = [k for k in rr if k.split("__")[0] == src]
        new = np.array([rr[k]["mouth_rel"] for k in ks]); old = np.array([rr[k]["old_mouth_rel"] for k in ks])
        rep["by_src"][src] = dict(n=len(ks), new_median=np.median(new, 0).round(3).tolist(), new_y_range=[float(new[:, 1].min()), float(new[:, 1].max())],
                                  old_median=np.median(old, 0).round(3).tolist(), old_below_frame=int((old[:, 1] > 1).sum()),
                                  new_below_frame=int((new[:, 1] > 1).sum()), new_y_gt_0_8=int((new[:, 1] > 0.8).sum()))
    # leak check
    HOME = "/scratch/th3482/Dysarthric_ASR/data/patients/splits/semg3_rcv_20261109_v1/roles"
    R = f"{SV}/a25/split/roles"; tk = lambda rs: {str(r.get("take_id")) for r in rs if r.get("take_id")}
    tx = lambda rs: {norm(r.get("transcript") or r.get("raw_sentence") or r.get("text")) for r in rs}
    ev = {"test57": jl(f"{R}/a21_v34_test.jsonl"), "home": jl(f"{R}/a20_home.jsonl"), "val43": jl(f"{HOME}/dc_v34_val.jsonl"),
          "val65": jl(f"{R}/t_val65.jsonl"), "oov50": jl(f"{R}/a19_s3_oov.jsonl"), "s3ov53": jl(f"{R}/a19_s3ov_test.jsonl"),
          "s3_30": jl(f"{R}/a19_s3_test.jsonl")}
    b70 = jl(f"{SV}/a21/gate/items.jsonl") + jl(f"{SV}/a24/conf/gate/items.jsonl"); assert len(b70) == 70
    heldout = [x for x in POOL.values() if x.get("role") == "heldout"]
    mine = [POOL[k] for k in rr]; mt, mx_ = tk(mine), tx(mine)
    leak = {f"clips_{n}": len(mt & tk(rs)) for n, rs in ev.items() if n in ("test57", "home", "val43")}
    leak["clips_heldout_role"] = len(set(rr) & {x["id"] for x in heldout})
    leak.update({f"text_{n}": len(mx_ & tx(rs)) for n, rs in ev.items() if n != "val43"}); leak["text_B70"] = len(mx_ & tx(b70))
    leak["empty_ids"] = sum(1 for k in ("test57", "home", "val43") if not tk(ev[k]))  # a role without take_id would make the clip check vacuous
    rep["leak"] = leak
    open(f"{O}/dataset_s8c.jsonl", "w").write("".join(json.dumps(dict(video=rr[cid(r)]["video"], caption=r["caption"])) + "\n" for r in DS))
    json.dump(rep, open(f"{O}/data_report.json", "w"), indent=1); print(json.dumps(rep, indent=1))
    sys.exit(3 if any(leak.values()) else 4 if short else 0)
