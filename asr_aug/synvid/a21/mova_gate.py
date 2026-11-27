"""A21 step 4: MOVA-720p text-to-video gate generation (README A21, gate G5). mova env, one GPU, model loaded once.
Same first frames and prompts as the LTX-2.5 gate. Mirrors scripts/inference_single.py (cp_size 1).
usage (from $SV/ext/MOVA): torchrun --nproc_per_node=1 mova_gate.py --seed 1 [--retry] [--limit N]"""
import argparse, json, os, sys, time

SV = "/scratch/pa2753/synvid"; CK = f"{SV}/models/mova/MOVA-720p"; G = os.environ.get("A21_G", f"{SV}/a21/mova")
SET = dict(generator="MOVA-720p", repo_commit="1591b25", height=704, width=704, fps=25, frames="4*ceil(25*(0.45*words+1.0)/4)+1",
           num_inference_steps=50, cfg_scale=5.0, sigma_shift=5.0, negative_prompt="repository default", offload="none", seeds=[1, 2])
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--retry", action="store_true")
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--offload", default="none", choices=["none", "cpu"])
a = ap.parse_args()
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
os.makedirs(f"{G}/raw", exist_ok=True)
IT = os.environ.get("A21_ITEMS", f"{SV}/a21/gate"); items = jl(f"{IT}/items.jsonl")
if a.retry:
    ok = {r["sid"] for r in jl(f"{G}/check.jsonl") if r["ok"]}; items = [it for it in items if it["sid"] not in ok]
items = [it for it in items if not os.path.exists(f"{G}/raw/{it['sid']}_s{a.seed}.mp4")]
if a.limit:
    items = items[: a.limit]
SET["offload"] = a.offload; SET["prompt_template"] = json.load(open(f"{IT}/prep.json"))["template"]
if not os.path.exists(f"{G}/settings.json"):
    json.dump(SET, open(f"{G}/settings.json", "w"), indent=1)
print(json.dumps(dict(todo=len(items), seed=a.seed, retry=a.retry)), flush=True)
if not items:
    sys.exit(0)

import torch

# Compute nodes have no Python headers (Python.h), so triton cannot build its CUDA driver and the triton-routed eager ops
# of torch 2.13 crash. Remove those overrides: the ops then run on the standard native kernels.
try:
    import torch._native.triton_utils as _tu
    _tu.deregister_op_overrides()
except Exception as e:
    print("triton override switch not applied:", e, flush=True)
import torch.distributed as dist
from PIL import Image
from torch.distributed.device_mesh import DeviceMesh

# Inference only: the repository imports its bitsandbytes optimiser registry at import time, and bitsandbytes is a
# training-only dependency. Empty stand-in for that one module (with a module spec); not used for generation.
import types, importlib.machinery as _im
def _stub(name, **attrs):
    m = types.ModuleType(name); m.__spec__ = _im.ModuleSpec(name, None); m.__dict__.update(attrs); sys.modules[name] = m; return m
_stub("mova.engine.optimizers.bnb_optimizers")
sys.path.insert(0, f"{SV}/ext/MOVA/scripts")
from inference_single import NEGATIVE_PROMPT
from mova.datasets.transforms.custom import crop_and_resize
from mova.diffusion.pipelines.pipeline_mova import MOVA
from mova.utils.data import save_video_with_audio

rank = int(os.environ.get("LOCAL_RANK", 0))
dist.init_process_group(backend="nccl", device_id=torch.device("cuda", rank)); torch.cuda.set_device(rank)
mesh = DeviceMesh("cuda", torch.arange(dist.get_world_size()).view(dist.get_world_size(), 1), mesh_dim_names=("dp", "cp"))
pipe = MOVA.from_pretrained(CK, torch_dtype=torch.bfloat16)
if a.offload == "cpu":
    pipe.enable_model_cpu_offload(rank)
else:
    pipe.to(torch.device("cuda", rank))
for it in items:
    t0 = time.time(); out = f"{G}/raw/{it['sid']}_s{a.seed}.mp4"; torch.manual_seed(a.seed)
    ref = crop_and_resize(Image.open(it["first_frame"]).convert("RGB"), height=SET["height"], width=SET["width"])
    video, audio = pipe(prompt=it["prompt"], negative_prompt=NEGATIVE_PROMPT, num_frames=it["frames_4k1"], image=ref,
                        height=SET["height"], width=SET["width"], video_fps=float(SET["fps"]),
                        num_inference_steps=SET["num_inference_steps"], sigma_shift=SET["sigma_shift"], cfg_scale=SET["cfg_scale"],
                        seed=a.seed, cp_mesh=mesh["cp"], remove_video_dit=False)
    save_video_with_audio(video[0], audio[0].cpu().squeeze(), out + ".tmp.mp4", fps=float(SET["fps"]),
                          sample_rate=pipe.audio_sample_rate, quality=9)
    os.replace(out + ".tmp.mp4", out)
    print(json.dumps(dict(sid=it["sid"], seed=a.seed, frames=it["frames_4k1"], sec=round(time.time() - t0, 1))), flush=True)
dist.destroy_process_group()
