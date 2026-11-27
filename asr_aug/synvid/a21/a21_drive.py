"""A21 step 10 driving audio for the 30 gate sentences (README A21), same recipe as the pool `drive/final` clips:
Higgs v2 base, the 3 stock voices round-robin, whisper-large-v3 check, HuBERT word timings, speech span time-stretched by
the frozen pool factor g (data/drive_report.json) times a jitter U[0.9, 1.1], lead / tail silence drawn from real
s3_train clips. Label rule of G5: whisper must match the sentence exactly (stricter than the pool's WER <= 0.10).
Two attempts per sentence (Higgs seed 1000 + i, then 2000 + i for sentences that failed). nemo_asr env, one GPU.
usage: a21_drive.py gen ATTEMPT | check | align | final"""
import json, os, random, re, subprocess, sys, tempfile

SV = "/scratch/pa2753/synvid"; C = f"{SV}/code"; O = f"{SV}/a21/drive"; os.makedirs(f"{O}/final", exist_ok=True)
sys.path.insert(0, C)
import make_drive as MD  # noqa: E402

jl = lambda p: [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []
items = jl(f"{SV}/a21/gate/items.jsonl")
norm = lambda t: " ".join(re.sub(r"[^a-z' ]", " ", t.lower()).split())


def ok_ids():
    return {r["id"].split("__")[0] for r in jl(f"{O}/whisper.jsonl") if norm(r["hyp"]) == norm(r["text"])}


def say(t):  # same casing as the pool text (data/text.json): capitalised, "I" upper case, no final full stop
    w = ["I" + x[1:] if x == "i" or x.startswith("i'") else x for x in t.split()]
    s = " ".join(w); return s[0].upper() + s[1:]


cmd = sys.argv[1]
if cmd == "gen":
    # as make_drive.cmd_gen: item i -> voice VOICES[i % 3], same Higgs model and sampling; seed 1000 * attempt + i
    import librosa, soundfile as sf
    sys.path.insert(0, "/scratch/pa2753/higgs_gen")
    from gen_higgs import Client, display_text
    att = int(sys.argv[2]); done = ok_ids() if att > 1 else set(); os.makedirs(f"{O}/gen", exist_ok=True)
    cl = Client("bosonai/higgs-audio-v2-generation-3B-base")
    params = dict(temperature=0.7, top_k=50, top_p=0.95, max_new_tokens=1024, ras_win_len=7, ras_win_max_num_repeat=2)
    refs = {v: (f"{MD.VDIR}/{v}.wav", open(f"{MD.VDIR}/{v}.txt").read().strip()) for v in MD.VOICES}
    with open(f"{O}/gen/gen_{att}.jsonl", "a") as meta:
        for i, it in enumerate(items):
            iid = f"{it['sid']}__a{att}"; p = f"{O}/gen/{iid}.wav"; p16 = f"{O}/gen/{iid}_16k.wav"
            if it["sid"] in done or os.path.exists(p16):
                continue
            v = MD.VOICES[i % 3]; seed = 1000 * att + i
            try:
                cl.generate(display_text(say(it["text"])), refs[v][0], refs[v][1], p, seed, params, "Generate audio following instruction")
                y, _ = librosa.load(p, sr=16000, mono=True); sf.write(p16 + ".tmp.wav", y, 16000); os.replace(p16 + ".tmp.wav", p16)
                rec = dict(id=iid, text=say(it["text"]), voice=v, seed=seed, wav=p16, sec=round(len(y) / 16000, 3))
            except Exception as e:
                rec = dict(id=iid, text=say(it["text"]), voice=v, error=f"{type(e).__name__}: {e}"[:300])
            meta.write(json.dumps(rec) + "\n"); meta.flush(); print(json.dumps(rec), flush=True)
elif cmd == "check":
    MD.cmd_check(type("A", (), dict(dir=f"{O}/gen", out=f"{O}/whisper.jsonl"))())
    r = jl(f"{O}/whisper.jsonl"); print(json.dumps(dict(attempts=len(r), exact=len(ok_ids()))))
elif cmd == "align":
    first = {}
    for r in sorted(jl(f"{O}/whisper.jsonl"), key=lambda r: r["id"]):
        if norm(r["hyp"]) == norm(r["text"]):
            first.setdefault(r["id"].split("__")[0], r)
    open(f"{O}/align_items.tsv", "w").write("".join(f"{r['id']}\t{r['wav']}\t{r['text']}\n" for r in first.values()))
    subprocess.run([sys.executable, f"{C}/align_words.py", "audio", "--items", f"{O}/align_items.tsv", "--out", f"{O}/audio_align.jsonl"], check=True)
else:
    import numpy as np, soundfile as sf
    from drive_final import atempo_chain
    g = json.load(open(f"{SV}/data/drive_report.json"))["g"]
    lip = json.load(open(f"{SV}/p1/lip_activity_s3_train.json"))
    real = [c for c in lip["per_clip"] if c.get("active_spw") is not None]
    leads, tails = [c["lead_s"] for c in real], [c["tail_s"] for c in real]
    al = {r["id"]: r for r in jl(f"{O}/audio_align.jsonl")}
    wh = {r["id"]: r for r in jl(f"{O}/whisper.jsonl")}
    rng = random.Random(20261207); out = []
    with tempfile.TemporaryDirectory() as tmp:
        for it in items:  # fixed order; one jitter / lead / tail draw per sentence whether or not it has audio
            j, lead, tail = rng.uniform(0.9, 1.1), rng.choice(leads), rng.choice(tails)
            ids = [k for k in al if k.split("__")[0] == it["sid"] and "words" in al[k] and al[k]["words"]]
            if not ids:
                continue
            x = al[ids[0]]; s, e = x["words"][0][1], x["words"][-1][2]
            p = f"{O}/final/{it['sid']}.wav"
            y, sr = sf.read(wh[ids[0]]["wav"], dtype="float32")
            i, o = os.path.join(tmp, "i.wav"), os.path.join(tmp, "o.wav")
            sf.write(i, y[int(s * sr):int(e * sr)], sr)
            subprocess.run([f"{SV}/envs/latentsync/bin/ffmpeg", "-loglevel", "error", "-y", "-i", i, "-filter:a", atempo_chain(1.0 / (g * j)),
                            "-ar", "16000", o], check=True)
            z, _ = sf.read(o, dtype="float32")
            z = np.concatenate([np.zeros(int(round(lead * 16000)), np.float32), z, np.zeros(int(round(tail * 16000)), np.float32)])
            sf.write(p, z, 16000)
            out.append(dict(sid=it["sid"], src=ids[0], text=it["text"], wav=p, sec=round(len(z) / 16000, 3), g=round(g, 4),
                            jitter=round(j, 4), lead_s=round(lead, 3), tail_s=round(tail, 3)))
    open(f"{O}/drive.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in out))
    print(json.dumps(dict(sentences=len(items), with_audio=len(out), sec_median=float(np.median([r["sec"] for r in out])))))
