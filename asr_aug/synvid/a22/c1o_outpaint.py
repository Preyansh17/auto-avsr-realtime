"""PLAN 7.25 C1O step 2 (GPU, latentsync env, diffusers 0.32.2): outpaint the O-arm canvases with SDXL inpainting 0.1
(local HF cache, offline). Per item k (heldout30 then conf40) and candidate j = 0..2: seed 20261225 + 1000 k + j.
Mask = outside the camera frame plus its outer 8 valid px (distance transform of the valid mask <= 8; first valid px = 1).
Composite: alpha = clip((dist - 1) / 8, 0, 1) (1 = real pixel kept exactly from 9 px in, ramp over the band, 0 = generated),
then LANCZOS to 768.
Output a22/c1o/work_{h,c}/<sid>_cand<j>.png. Restart-safe (existing candidates are kept).
usage: c1o_outpaint.py"""
import json, os
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from diffusers import StableDiffusionXLInpaintPipeline

SV = Path("/scratch/pa2753/synvid"); O = SV / "a22/c1o"; MODEL = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
PROMPT = "a realistic photo of a person at home, head and shoulders, front-facing, indoor room, natural light"
NEG = "text, watermark, cartoon, painting, deformed, extra face, extra person, hands"
BAND = 8; NC = 3; SEED0 = 20261225
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
assert os.environ.get("HF_HUB_OFFLINE") == "1", "run offline (model must already be in HF_HOME)"
pipe = StableDiffusionXLInpaintPipeline.from_pretrained(MODEL, torch_dtype=torch.float16, variant="fp16").to("cuda")
pipe.set_progress_bar_config(disable=True)
pipe.vae.register_to_config(force_upcast=True)  # repo ships force_upcast False; fp32 VAE encode/decode = guard against black fp16 output
k = -1; log = []
for st in ("h", "c"):
    Wk = O / f"work_{st}"
    for g in jl(Wk / "geom.jsonl"):
        k += 1; sid = g["sid"]
        canvas = cv2.imread(str(Wk / f"{sid}_canvas.png"))[:, :, ::-1]; valid = cv2.imread(str(Wk / f"{sid}_valid.png"), 0)
        dist = cv2.distanceTransform((valid > 0).astype(np.uint8), cv2.DIST_L2, 5)
        alpha = np.clip((dist - 1) / BAND, 0, 1)[..., None]; mask = ((dist <= BAND) * 255).astype(np.uint8)  # 8 valid px repainted + ramp
        for j in range(NC):
            out = Wk / f"{sid}_cand{j}.png"
            if out.exists(): continue
            seed = SEED0 + 1000 * k + j
            gen = pipe(prompt=PROMPT, negative_prompt=NEG, image=Image.fromarray(canvas), mask_image=Image.fromarray(mask),
                       height=1024, width=1024, num_inference_steps=30, guidance_scale=7.0, strength=0.99,
                       generator=torch.Generator("cuda").manual_seed(seed)).images[0]
            gen = np.asarray(gen.convert("RGB"), np.float64)
            if gen.shape[:2] != canvas.shape[:2]: gen = cv2.resize(gen, canvas.shape[1::-1], interpolation=cv2.INTER_LANCZOS4)
            comp = alpha * canvas.astype(np.float64) + (1 - alpha) * gen
            Image.fromarray(np.clip(np.round(comp), 0, 255).astype(np.uint8)).resize((768, 768), Image.LANCZOS).save(out)
            m = mask > 0; log.append(dict(sid=sid, set=st, k=k, j=j, seed=seed, masked_mean=round(float(gen[m].mean()), 2), masked_sd=round(float(gen[m].std()), 2)))
(O / "outpaint_log.jsonl").open("a").write("".join(json.dumps(r) + "\n" for r in log))
print("outpaint done:", len(log), "new candidates; items", k + 1)
