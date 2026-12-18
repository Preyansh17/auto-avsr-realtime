"""A21 text-to-video label check (README A21): whisper-large-v3 on the generated audio must equal the sentence after
normalisation (WER 0), else the attempt is dropped. nemo_asr env, HF cache offline.
usage: a21_check.py <gen_dir>   reads <gen_dir>/raw/<sid>_s<seed>.mp4, appends <gen_dir>/check.jsonl"""
import glob, json, os, re, subprocess, sys
import numpy as np, torch
from transformers import pipeline

SV = os.environ.get("SYNVID_ROOT", "/scratch/pa2753/synvid"); FFMPEG = os.environ.get("FFMPEG", f"{SV}/envs/latentsync/bin/ffmpeg"); G = sys.argv[1]
norm = lambda t: re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", t.lower().replace("’", "'").replace("-", " "))).strip()
items = {r["sid"]: r for r in map(json.loads, open(os.environ.get("A21_ITEMS", f"{SV}/a21/gate") + "/items.jsonl"))}
out = f"{G}/check.jsonl"
done = {(r["sid"], r["seed"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
todo = []
for p in sorted(glob.glob(f"{G}/raw/*_s*.mp4")):
    sid, seed = os.path.basename(p)[:-4].rsplit("_s", 1)
    if (sid, int(seed)) not in done:
        todo.append((sid, int(seed), p))
asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3", torch_dtype=torch.float16, device="cuda:0") if todo else None
with open(out, "a") as fo:
    for sid, seed, p in todo:
        r = subprocess.run([FFMPEG, "-loglevel", "error", "-i", p, "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True)
        y = np.frombuffer(r.stdout, dtype=np.float32)
        hyp = asr({"raw": y, "sampling_rate": 16000}, generate_kwargs=dict(language="en", task="transcribe"))["text"] if len(y) > 1600 else ""
        fo.write(json.dumps(dict(sid=sid, seed=seed, path=p, text=items[sid]["text"], hyp=hyp, audio_sec=round(len(y) / 16000, 2),
                                 ok=bool(norm(hyp) == norm(items[sid]["text"])))) + "\n"); fo.flush()
rows = [json.loads(l) for l in open(out)]
print(json.dumps(dict(attempts=len(rows), ok=sum(r["ok"] for r in rows), sentences_ok=len({r["sid"] for r in rows if r["ok"]}))))
