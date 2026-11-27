"""A21 step 6: LTX-2.5 I2V LoRA training set from the patient pool (README A21 "Step 6 design").
Clips = t2m2 pool role gen_train (882; heldout30 sentences excluded). Per clip:
  tts     Higgs v2 base, 3 stock voices round-robin, seed 1000 * attempt + i (as a21_drive.py)      [nemo_asr env, GPU]
  check   whisper-large-v3, exact match after normalisation (G5 label rule); attempt 2 only for failures
  align   HuBERT word timings of the first exact-match attempt
  retime  piecewise retime onto the patient's video-CTC word timings (t2m2/align/video_align.jsonl), align_words.py
  render  raw source video -> 25 fps, square crop of side min(W, H) centred on the median mouth position (devcrop
          affine), 768x768, F frames = smallest 8k+1 >= last word end + 6 (capped at the clip, >= last word end + 1);
          retimed audio trimmed to F / 25 s, stereo; mp4 + dataset.jsonl {video, caption}
Caption = the gate prompt template with the transcript (trigger word added by the trainer's lora_trigger).
usage: a21_lora_data.py tts ATTEMPT SHARD NSHARD | check | align | retime | render SHARD NSHARD | dataset
env A21_CROP=0.7 (render, dataset): square side 0.7 x min(W, H) -> clips_c70/, render_c70_*.jsonl, dataset_c70.jsonl"""
import json, os, re, subprocess, sys

SV = "/scratch/pa2753/synvid"; C = f"{SV}/code"; O = f"{SV}/a21/lora"; FF = f"{SV}/envs/latentsync/bin/ffmpeg"
CROP = float(os.environ.get("A21_CROP", "1")); SUF = "" if CROP == 1 else f"_c{round(CROP * 100)}"
for d in ("tts", "retimed", "clips" + SUF):
    os.makedirs(f"{O}/{d}", exist_ok=True)
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []
norm = lambda t: " ".join(re.sub(r"[^a-z' ]", " ", t.lower().replace("-", " ")).split())
pool = [x for x in jl(f"{SV}/t2m2/pool/pool.jsonl") if x.get("role") == "gen_train"]
pool.sort(key=lambda x: x["id"])


def say(t):
    t = t.strip(); return t[0].upper() + t[1:] if t else t


def ok_first():
    first = {}
    for r in sorted(jl(f"{O}/whisper.jsonl"), key=lambda r: r["id"]):
        if norm(r["hyp"]) == norm(r["text"]):
            first.setdefault(r["id"].rsplit("__a", 1)[0], r)
    return first


cmd = sys.argv[1]
if cmd == "tts":
    import librosa, soundfile as sf
    sys.path.insert(0, C); sys.path.insert(0, "/scratch/pa2753/higgs_gen")
    import make_drive as MD
    from gen_higgs import Client, display_text
    att, sh, nsh = map(int, sys.argv[2:5]); done = set(ok_first()) if att > 1 else set()
    cl = Client("bosonai/higgs-audio-v2-generation-3B-base")
    params = dict(temperature=0.7, top_k=50, top_p=0.95, max_new_tokens=1024, ras_win_len=7, ras_win_max_num_repeat=2)
    refs = {v: (f"{MD.VDIR}/{v}.wav", open(f"{MD.VDIR}/{v}.txt").read().strip()) for v in MD.VOICES}
    with open(f"{O}/tts/gen_{att}_{sh}.jsonl", "a") as meta:
        for i, x in enumerate(pool):
            if i % nsh != sh or x["id"] in done:
                continue
            iid = f"{x['id']}__a{att}"; p = f"{O}/tts/{iid}.wav"; p16 = f"{O}/tts/{iid}_16k.wav"
            if os.path.exists(p16):
                continue
            v = MD.VOICES[i % 3]; seed = 1000 * att + i; text = say(x["transcript"])
            try:
                cl.generate(display_text(text), refs[v][0], refs[v][1], p, seed, params, "Generate audio following instruction")
                y, _ = librosa.load(p, sr=16000, mono=True); sf.write(p16 + ".tmp.wav", y, 16000); os.replace(p16 + ".tmp.wav", p16)
                rec = dict(id=iid, text=text, voice=v, seed=seed, wav=p16, sec=round(len(y) / 16000, 3))
            except Exception as e:
                rec = dict(id=iid, text=text, voice=v, error=f"{type(e).__name__}: {e}"[:300])
            meta.write(json.dumps(rec) + "\n"); meta.flush()
elif cmd == "check":
    sys.path.insert(0, C)
    import make_drive as MD
    MD.cmd_check(type("A", (), dict(dir=f"{O}/tts", out=f"{O}/whisper.jsonl"))())
    print(json.dumps(dict(attempts=len(jl(f"{O}/whisper.jsonl")), exact=len(ok_first()), clips=len(pool))))
elif cmd == "align":
    f = ok_first()
    open(f"{O}/align_items.tsv", "w").write("".join(f"{r['id']}\t{r['wav']}\t{r['text']}\n" for r in f.values()))
    subprocess.run([sys.executable, f"{C}/align_words.py", "audio", "--items", f"{O}/align_items.tsv", "--out", f"{O}/audio_align.jsonl"], check=True)
elif cmd == "retime":
    f = ok_first()
    open(f"{O}/pairs.txt", "w").write("".join(f"{k} {r['id']}\n" for k, r in sorted(f.items())))
    # align_words retime keys the video side by take_id; video_align.jsonl uses "id" -> write a keyed copy
    va = jl(f"{SV}/t2m2/align/video_align.jsonl")
    open(f"{O}/video_align_keyed.jsonl", "w").write("".join(json.dumps(dict(r, take_id=r["id"])) + "\n" for r in va))
    subprocess.run([sys.executable, f"{C}/align_words.py", "retime", "--video-align", f"{O}/video_align_keyed.jsonl",
                    "--audio-align", f"{O}/audio_align.jsonl", "--pairs", f"{O}/pairs.txt", "--out-dir", f"{O}/retimed",
                    "--out", f"{O}/retime.jsonl"], check=True)
elif cmd == "render":
    import numpy as np
    sh, nsh = map(int, sys.argv[2:4])
    rt = {r["take_id"]: r for r in jl(f"{O}/retime.jsonl") if "wav" in r}
    va = {r["id"]: r for r in jl(f"{SV}/t2m2/align/video_align.jsonl")}
    tmpl = json.load(open(f"{SV}/a21/gate/prep.json"))["template"]

    def sentence(t):  # same formatting as a21_gate_prep.sentence (the gate prompts)
        w = ["I" + x[1:] if x == "i" or x.startswith("i'") else x for x in t.split()]
        s = " ".join(w); return s[0].upper() + s[1:] + "."
    with open(f"{O}/render{SUF}_{sh}.jsonl", "a") as fo:
        for i, x in enumerate(pool):
            if i % nsh != sh or x["id"] not in rt:
                continue
            out = f"{O}/clips{SUF}/{x['id']}.mp4"
            if os.path.exists(out):
                continue
            v = va[x["id"]]; n = v["frames"]; end = v["words"][-1][2]
            F = 8 * -(-(end + 6 - 1) // 8) + 1
            if F > n:
                F = 8 * ((n - 1) // 8) + 1
            rec = dict(id=x["id"])
            if F < 25 or F < end + 1:
                rec["skip"] = f"too short: frames {n}, last word end {end}"
            else:
                d = np.load(f"{SV}/t2m2/crops/npz/{x['id']}.npz", allow_pickle=True)
                W, H = int(d["width"]), int(d["height"]); ok = np.nonzero(~d["missing"].astype(bool))[0]
                cs = [np.linalg.solve(m[:, :2], np.array([48.0, 48.0]) - m[:, 2]) for m in d["matrix"][ok].astype(np.float64)]
                cx, cy = np.median(np.array(cs), 0); s = int(round(min(W, H) * CROP))
                x0 = int(round(min(max(cx - s / 2, 0), W - s))); y0 = int(round(min(max(cy - s / 2, 0), H - s)))
                st = f"{O}/clips{SUF}/{x['id']}_st.wav"
                subprocess.run([FF, "-loglevel", "error", "-y", "-i", rt[x["id"]]["wav"], "-t", f"{F / 25:.4f}", "-ac", "2", st], check=True)
                subprocess.run([FF, "-loglevel", "error", "-y", "-i", x["video"], "-i", st, "-map", "0:v:0", "-map", "1:a:0",
                                "-vf", f"fps=25,crop={s}:{s}:{x0}:{y0},scale=768:768:flags=lanczos", "-frames:v", str(F),
                                "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", out + ".tmp.mp4"], check=True)
                os.replace(out + ".tmp.mp4", out); os.remove(st)
                rec.update(video=out, frames=F, last_word_end=end, box=[x0, y0, s], src_size=[W, H],
                           caption=tmpl.format(s=sentence(norm(x["transcript"]))), transcript=x["transcript"])
            fo.write(json.dumps(rec) + "\n"); fo.flush()
else:
    import glob
    rows = [r for f in sorted(glob.glob(f"{O}/render{SUF}_*.jsonl")) if re.fullmatch(rf"render{SUF}_\d+\.jsonl", os.path.basename(f)) for r in jl(f) if "video" in r and os.path.exists(r["video"])]
    open(f"{O}/dataset{SUF}.jsonl", "w").write("".join(json.dumps(dict(video=r["video"], caption=r["caption"])) + "\n" for r in rows))
    import collections
    rep = dict(pool=len(pool), tts_exact=len(ok_first()), retimed=sum("wav" in r for r in jl(f"{O}/retime.jsonl")),
               rendered=len(rows), frames=dict(sorted(collections.Counter(r["frames"] for r in rows).items())),
               by_src=dict(collections.Counter(r["id"].split("__")[0] for r in rows)))
    json.dump(rep, open(f"{O}/data_report{SUF}.json", "w"), indent=1); print(json.dumps(rep))
