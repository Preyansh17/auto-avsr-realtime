"""A21 step 11: Wan2.2-S2V-14B audio-driven gate generation (README A21, gate G5). wan env, one GPU, model loaded once.
Patient first frame (a21/gate/frames) + the gate prompt + the step-10 driving audio (a21/drive/final, exact whisper match).
Repository defaults for s2v-14B (config: 40 steps, guide 4.5, shift 3, unipc; size 1024*704 area, 80 frames per chunk,
chunks from the audio length). Model output is 16 fps; it is resampled to 25 fps (frame repeat, ffmpeg fps filter)
and the driving audio is muxed in, trimmed to the shorter stream (repository merge rule).
usage: wan_gate.py --seed 1 (run from ext/Wan2.2)"""
import argparse, json, os, subprocess, sys, time

SV = "/scratch/pa2753/synvid"; CK = f"{SV}/models/wan2.2-s2v-14b"; G = os.environ.get("A21_G", f"{SV}/a21/wan_s2v")
FFMPEG = f"{SV}/envs/latentsync/bin/ffmpeg"
SET = dict(generator="Wan2.2-S2V-14B", repo_commit="1ea34ff", size_area="1024*704", infer_frames=80, num_repeat="from audio",
           steps=40, guide=4.5, shift=3.0, solver="unipc", model_fps=16, out_fps=25, offload_model=False, convert_model_dtype=True,
           audio="a21/drive/final (Higgs, rate-matched, exact whisper match)", seeds=[1])
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--retry", action="store_true")
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
os.makedirs(f"{G}/raw", exist_ok=True); os.makedirs(f"{G}/tmp", exist_ok=True)
IT = os.environ.get("A21_ITEMS", f"{SV}/a21/gate"); items = jl(f"{IT}/items.jsonl")
drv = {r["sid"]: r for r in jl(f"{SV}/a21/drive/drive.jsonl")}
items = [dict(it, audio=drv[it["sid"]]["wav"]) for it in items if it["sid"] in drv]
items = [it for it in items if not os.path.exists(f"{G}/raw/{it['sid']}_s{a.seed}.mp4")]
if a.limit:
    items = items[: a.limit]
SET["prompt_template"] = json.load(open(f"{IT}/prep.json"))["template"]
if not os.path.exists(f"{G}/settings.json"):
    json.dump(SET, open(f"{G}/settings.json", "w"), indent=1)
print(json.dumps(dict(todo=len(items), seed=a.seed)), flush=True)
if not items:
    sys.exit(0)

import torch
sys.path.insert(0, os.getcwd())
import wan
from wan.configs import MAX_AREA_CONFIGS, WAN_CONFIGS
from wan.utils.utils import save_video

cfg = WAN_CONFIGS["s2v-14B"]
s2v = wan.WanS2V(config=cfg, checkpoint_dir=CK, device_id=0, rank=0, t5_fsdp=False, dit_fsdp=False, use_sp=False, t5_cpu=False,
                 convert_model_dtype=SET["convert_model_dtype"])
for it in items:
    t0 = time.time(); out = f"{G}/raw/{it['sid']}_s{a.seed}.mp4"; t16 = f"{G}/tmp/{it['sid']}_16.mp4"
    with torch.inference_mode():
        video = s2v.generate(input_prompt=it["prompt"], ref_image_path=it["first_frame"], audio_path=it["audio"], enable_tts=False,
                             tts_prompt_audio=None, tts_prompt_text=None, tts_text=None, num_repeat=None, pose_video=None,
                             max_area=MAX_AREA_CONFIGS[SET["size_area"]], infer_frames=SET["infer_frames"], shift=SET["shift"],
                             sample_solver=SET["solver"], sampling_steps=SET["steps"], guide_scale=SET["guide"], seed=a.seed,
                             offload_model=SET["offload_model"], init_first_frame=False)
    save_video(tensor=video[None], save_file=t16, fps=cfg.sample_fps, nrow=1, normalize=True, value_range=(-1, 1))
    n16 = int(video.shape[1]); del video
    subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-i", t16, "-i", it["audio"], "-filter:v", "fps=25", "-c:v", "libx264", "-crf", "12",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", out + ".tmp.mp4"], check=True)
    os.replace(out + ".tmp.mp4", out); os.remove(t16)
    print(json.dumps(dict(sid=it["sid"], seed=a.seed, frames16=n16, sec=round(time.time() - t0, 1))), flush=True)
