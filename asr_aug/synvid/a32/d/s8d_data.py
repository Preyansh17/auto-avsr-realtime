"""PLAN 8.4.3 S8d: the S8b iPhone LoRA training set (a24/s8/dataset_iphone.jsonl, 359 clips: real 70 + v34 289) with ONE change,
the clip window. Square box, 768 px, crf 16, captions: copied from each clip's S8b render record (a21/lora/render_*.jsonl or
a24/s8/render_*.jsonl). S8b took frames [0, F), F = min(smallest 8k+1 >= last word end + 6, 8*floor((n-1)/8)+1); S8d takes the LAST
F_d = 8*floor((n-1)/8)+1 frames (n = source frames at 25 fps): the natural tail is kept whole, the (n-1) mod 8 rounding frames come off
the start. Two ffmpeg passes: full clip at 25 fps cropped / scaled, lossless (crf 0) -> count n -> last F_d frames at crf 16.
  render SH NSH  -> a32/d/s8d/clips/<id>.mp4, render_<SH>.jsonl (frames, n25, start_drop, end_drop=0, s8b_frames)   [CPU]
  dataset        -> a32/d/s8d/dataset_s8d.jsonl (video, caption; same order as dataset_iphone) + data_report.json:
                    frame-count check (every clip == F_d, exit 4), window check (end_drop 0 everywhere, start_drop in [0, 7],
                    exit 5), leak check copied from a26/s8c_data.py (exit 3). Counts only."""
import collections, glob, json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SV = "/scratch/pa2753/synvid"; O = f"{SV}/a32/d/s8d"; FF = f"{SV}/envs/latentsync/bin/ffmpeg"; FP = f"{SV}/envs/latentsync/bin/ffprobe"
os.makedirs(f"{O}/clips", exist_ok=True)
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []
norm = lambda t: " ".join(re.sub(r"[^a-z' ]", " ", (t or "").lower().replace("-", " ")).split())
cid = lambda r: os.path.basename(r["video"])[:-4]
DS = jl(f"{SV}/a24/s8/dataset_iphone.jsonl"); assert len(DS) == 359, len(DS)
REC = {r["id"]: r for f in sorted(glob.glob(f"{SV}/a21/lora/render_*.jsonl")) + sorted(glob.glob(f"{SV}/a24/s8/render_*.jsonl"))
       if re.fullmatch(r"render_\d+\.jsonl", os.path.basename(f)) for r in jl(f) if "video" in r}
POOL = {x["id"]: x for x in jl(f"{SV}/t2m2/pool/pool.jsonl")}



cmd = sys.argv[1]
nf_path = lambda p: int(subprocess.run([FP, "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=nb_read_frames",
                                        "-of", "csv=p=0", p], capture_output=True, text=True, check=True).stdout.strip())
if cmd == "render":
    sh, nsh = map(int, sys.argv[2:4])
    with open(f"{O}/render_{sh}.jsonl", "a") as fo:
        for i, r in enumerate(DS):
            k = cid(r); out = f"{O}/clips/{k}.mp4"
            if i % nsh != sh or os.path.exists(out): continue
            o = REC[k]; x = POOL[k]; x0, y0, s = o["box"]; full = out + ".full.mp4"
            subprocess.run([FF, "-loglevel", "error", "-y", "-i", x["video"], "-map", "0:v:0", "-an",
                            "-vf", f"fps=25,crop={s}:{s}:{x0}:{y0},scale=768:768:flags=lanczos",
                            "-c:v", "libx264", "-crf", "0", "-pix_fmt", "yuv420p", full], check=True)
            n = nf_path(full); F = 8 * ((n - 1) // 8) + 1; k0 = n - F
            subprocess.run([FF, "-loglevel", "error", "-y", "-i", full, "-vf", f"select=gte(n\\,{k0}),setpts=N/FRAME_RATE/TB",
                            "-frames:v", str(F), "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", out + ".tmp.mp4"], check=True)
            os.replace(out + ".tmp.mp4", out); os.remove(full)
            fo.write(json.dumps(dict(id=k, video=out, frames=F, n25=n, start_drop=k0, end_drop=n - k0 - F, box=[x0, y0, s],
                                     s8b_frames=int(o["frames"]), src_size=o.get("src_size"))) + "\n"); fo.flush()
elif cmd == "dataset":
    rr = {r["id"]: r for f in sorted(glob.glob(f"{O}/render_*.jsonl")) for r in jl(f) if os.path.exists(r["video"])}
    miss = [cid(r) for r in DS if cid(r) not in rr]; assert not miss, f"{len(miss)} clips not rendered"
    # frame-count check: -frames:v F silently gives fewer frames if the source is short; every clip must have exactly F
    nf = lambda k: int(subprocess.run([FP, "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=nb_read_frames",
                                       "-of", "csv=p=0", rr[k]["video"]], capture_output=True, text=True, check=True).stdout.strip())
    with ThreadPoolExecutor(16) as ex: got = dict(zip(rr, ex.map(nf, list(rr))))
    short = sorted(k for k in rr if got[k] != int(rr[k]["frames"]))
    sd = np.array([rr[k]["start_drop"] for k in rr]); ed = np.array([rr[k]["end_drop"] for k in rr])
    extra = np.array([rr[k]["frames"] + rr[k]["start_drop"] - rr[k]["s8b_frames"] for k in rr])  # source end frames S8b lacked
    rep = dict(n=len(rr), frames_mismatch=len(short), end_drop_nonzero=int((ed != 0).sum()),
               start_drop_out_of_range=int(((sd < 0) | (sd > 7)).sum()),
               start_drop_s=dict(median=float(np.median(sd)) / 25, mean=float(sd.mean()) / 25, max=int(sd.max())),
               tail_frames_gained_vs_s8b=dict(median=float(np.median(extra)), mean=float(extra.mean()), p90=float(np.percentile(extra, 90)),
                                              clips_gaining=int((extra > 0).sum())),
               frames=dict(median=float(np.median([rr[k]["frames"] for k in rr])), max=int(max(rr[k]["frames"] for k in rr))))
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
    open(f"{O}/dataset_s8d.jsonl", "w").write("".join(json.dumps(dict(video=rr[cid(r)]["video"], caption=r["caption"])) + "\n" for r in DS))
    json.dump(rep, open(f"{O}/data_report.json", "w"), indent=1); print(json.dumps(rep, indent=1))
    sys.exit(3 if any(leak.values()) else 4 if short else 5 if rep["end_drop_nonzero"] or rep["start_drop_out_of_range"] else 0)
