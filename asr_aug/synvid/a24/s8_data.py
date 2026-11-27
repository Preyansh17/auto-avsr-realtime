"""A24 S8 (PLAN.md 7.3 S8, 7.8): video-only LoRA training sets without the TTS-audio filter.
The A21 LoRA set kept 725 of the 882 gen_train pool clips (heldout30 sentences excluded) because clips whose Higgs TTS
failed the whisper / retime checks were dropped. A video-only LoRA does not need audio, so S8 uses every clip:
  render   the gen_train clips missing from a21/lora/dataset.jsonl, rendered exactly as a21_lora_data.py render (25 fps,
           square side min(W, H) round the median mouth, 768x768, F = smallest 8k+1 >= last word end + 6) but video only
           -> a24/s8/clips/<id>.mp4, render.jsonl, dataset_new.jsonl (to preprocess)      [usr2 env, CPU]
  link     after preprocessing dataset_new into a24/s8/pre_new: build trainer roots of symlinks to the .pt files
           pre_all    = a21/lora/precomputed (725) + pre_new                    (S8a)
           pre_iphone = the subset whose source is iPhone (real, v34; S2)       (S8b)
           each with latents/ and conditions/ (no audio), + dataset_<name>.jsonl listing the clips
usage: s8_data.py render SHARD NSHARD | link"""
import collections, json, os, re, subprocess, sys

SV = "/scratch/pa2753/synvid"; L = f"{SV}/a21/lora"; O = f"{SV}/a24/s8"; FF = f"{SV}/envs/latentsync/bin/ffmpeg"
os.makedirs(f"{O}/clips", exist_ok=True)
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []
norm = lambda t: " ".join(re.sub(r"[^a-z' ]", " ", t.lower().replace("-", " ")).split())
pool = sorted([x for x in jl(f"{SV}/t2m2/pool/pool.jsonl") if x.get("role") == "gen_train"], key=lambda x: x["id"])
have = {os.path.basename(r["video"])[:-4] for r in jl(f"{L}/dataset.jsonl")}
IPHONE = ("real", "v34")


def sentence(t):  # = a21_lora_data.render
    w = ["I" + x[1:] if x == "i" or x.startswith("i'") else x for x in t.split()]
    s = " ".join(w); return s[0].upper() + s[1:] + "."


cmd = sys.argv[1]
if cmd == "render":
    import numpy as np
    sh, nsh = map(int, sys.argv[2:4])
    va = {r["id"]: r for r in jl(f"{SV}/t2m2/align/video_align.jsonl")}
    tmpl = json.load(open(f"{SV}/a21/gate/prep.json"))["template"]
    todo = [x for x in pool if x["id"] not in have]
    with open(f"{O}/render_{sh}.jsonl", "a") as fo:
        for i, x in enumerate(todo):
            out = f"{O}/clips/{x['id']}.mp4"
            if i % nsh != sh or os.path.exists(out):
                continue
            rec = dict(id=x["id"])
            if x["id"] not in va:
                rec["skip"] = "no video alignment"
            else:
                v = va[x["id"]]; n = v["frames"]; end = v["words"][-1][2]
                F = 8 * -(-(end + 6 - 1) // 8) + 1
                if F > n:
                    F = 8 * ((n - 1) // 8) + 1
                if F < 25 or F < end + 1:
                    rec["skip"] = f"too short: frames {n}, last word end {end}"
                else:
                    d = np.load(f"{SV}/t2m2/crops/npz/{x['id']}.npz", allow_pickle=True)
                    W, H = int(d["width"]), int(d["height"]); ok = np.nonzero(~d["missing"].astype(bool))[0]
                    cs = [np.linalg.solve(m[:, :2], np.array([48.0, 48.0]) - m[:, 2]) for m in d["matrix"][ok].astype(np.float64)]
                    cx, cy = np.median(np.array(cs), 0); s = min(W, H)
                    x0 = int(round(min(max(cx - s / 2, 0), W - s))); y0 = int(round(min(max(cy - s / 2, 0), H - s)))
                    subprocess.run([FF, "-loglevel", "error", "-y", "-i", x["video"], "-map", "0:v:0", "-an",
                                    "-vf", f"fps=25,crop={s}:{s}:{x0}:{y0},scale=768:768:flags=lanczos", "-frames:v", str(F),
                                    "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", out + ".tmp.mp4"], check=True)
                    os.replace(out + ".tmp.mp4", out)
                    rec.update(video=out, frames=F, last_word_end=end, box=[x0, y0, s], src_size=[W, H],
                               caption=tmpl.format(s=sentence(norm(x["transcript"]))), transcript=x["transcript"])
            fo.write(json.dumps(rec) + "\n"); fo.flush()
elif cmd == "link":
    import glob
    new = [r for f in sorted(glob.glob(f"{O}/render_*.jsonl")) for r in jl(f) if "video" in r and os.path.exists(r["video"])]
    open(f"{O}/dataset_new.jsonl", "w").write("".join(json.dumps(dict(video=r["video"], caption=r["caption"])) + "\n" for r in new))
    if len(sys.argv) > 2 and sys.argv[2] == "dataset_only":
        print(json.dumps(dict(new=len(new), skipped=sum("skip" in r for f in glob.glob(f"{O}/render_*.jsonl") for r in jl(f))))); sys.exit()
    rows = [dict(r, root=f"{L}/precomputed") for r in jl(f"{L}/dataset.jsonl")] + [dict(r, root=f"{O}/pre_new") for r in jl(f"{O}/dataset_new.jsonl")]
    rep = {}
    for name, keep in (("all", lambda i: True), ("iphone", lambda i: i.split("__")[0] in IPHONE)):
        R = f"{O}/pre_{name}"; n = 0; by = collections.Counter(); miss = []
        for r in rows:
            cid = os.path.basename(r["video"])[:-4]
            if not keep(cid):
                continue
            srcs = {k: f"{r['root']}/{k}/clips/{cid}.pt" for k in ("latents", "conditions")}
            if not all(os.path.exists(p) for p in srcs.values()):
                miss.append(cid); continue
            for k, p in srcs.items():
                os.makedirs(f"{R}/{k}/clips", exist_ok=True); dst = f"{R}/{k}/clips/{cid}.pt"
                try:
                    os.symlink(p, dst)
                except FileExistsError:  # rerun, or the other S8 job linked it
                    pass
            n += 1; by[cid.split("__")[0]] += 1
        m = f"{L}/precomputed/preprocess_manifest.json"
        if os.path.exists(m) and not os.path.exists(f"{R}/preprocess_manifest.json"):
            subprocess.run(["cp", m, f"{R}/preprocess_manifest.json"], check=True)
        open(f"{O}/dataset_{name}.jsonl", "w").write("".join(json.dumps(dict(video=r["video"], caption=r["caption"])) + "\n"
                                                         for r in rows if keep(os.path.basename(r["video"])[:-4])
                                                         and os.path.basename(r["video"])[:-4] not in miss))
        rep[name] = dict(clips=n, by_src=dict(by), missing_pt=miss[:10], n_missing=len(miss))
    json.dump(rep, open(f"{O}/link_report.json", "w"), indent=1); print(json.dumps(rep))
