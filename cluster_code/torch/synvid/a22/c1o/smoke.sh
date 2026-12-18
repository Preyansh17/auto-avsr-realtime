#!/bin/bash
set -eo pipefail
SV=/scratch/pa2753/synvid; X=$SV/a22/code; export PYTHONNOUSERSITE=1 HF_HOME=/scratch/pa2753/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8
PYTHONPATH=$SV/a22/c1o/pylib $SV/envs/latentsync/bin/python $X/c1o_items.py | tail -4
PYTHONPATH=$SV/a22/c1o/pylib $SV/envs/latentsync/bin/python -c "
import torch; from diffusers import StableDiffusionXLInpaintPipeline as P
p = P.from_pretrained(\"diffusers/stable-diffusion-xl-1.0-inpainting-0.1\", torch_dtype=torch.float16, variant=\"fp16\")
print(\"load ok\", type(p.unet).__name__, p.vae.config.force_upcast)"
$SV/envs/devcrop/bin/python - <<"PY"
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision
T = "/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105/code/third_party/usr2_e9e9c94/preprocessing/face_landmarker.task"
d = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path=T), num_faces=2, running_mode=vision.RunningMode.IMAGE))
for f in ["/scratch/pa2753/synvid/a22/c1o/items_h_R/frames/a_00.png", "/scratch/pa2753/synvid/a22/c1/items_h/frames/a_00.png", "/scratch/pa2753/synvid/a22/c1o/work_h/a_00_src.png"]:
    r = d.detect(mp.Image.create_from_file(f)).face_landmarks
    print(f.split("synvid/")[1], "faces", len(r), "lip", None if not r else (round((r[0][13].x + r[0][14].x) / 2, 3), round((r[0][13].y + r[0][14].y) / 2, 3)))
PY
