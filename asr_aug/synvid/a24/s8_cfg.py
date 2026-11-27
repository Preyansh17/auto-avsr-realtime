"""A24 S8 trainer config (PLAN.md 7.3 S8, 7.8): the A21 `vidonly` LoRA recipe (a21_lora_cfg.py VAR=vidonly: rank 32,
attn1/attn2/video-FFN targets, no audio, first-frame probability 1.0, lr 1e-4 linear, 2,000 steps, checkpoints every 500)
with only the data changed. env S8 = new (preprocess the clips the TTS filter dropped) | all (S8a) | iphone (S8b).
-> a24/s8/s8_<S8>.yaml, output a24/s8/train_<S8>"""
import glob, os, yaml

SV = "/scratch/pa2753/synvid"; O = f"{SV}/a24/s8"; S8 = os.environ["S8"]; assert S8 in ("new", "all", "iphone", "iphone4k"), S8
DATA = "iphone" if S8 == "iphone4k" else S8  # iphone4k (PLAN 7.13 V3): S8b data, 4,000 steps
c = yaml.safe_load(open(f"{SV}/a21/lora/a21_lora_vidonly.yaml"))
ts = c["training_strategy"]
ts["data"].update(preprocessed_data_root=f"{O}/pre_{DATA}", dataset_file=f"{O}/dataset_{DATA}.jsonl")
if S8 == "iphone4k":
    c["optimization"]["steps"] = 4000
OUT = f"{O}/train_{S8}"
c["checkpoints"].update(load_checkpoint=f"{OUT}/checkpoints" if glob.glob(f"{OUT}/checkpoints/step_*") else None)
c["output_dir"] = OUT; c["allow_stale_preprocessed"] = True
yaml.safe_dump(c, open(f"{O}/s8_{S8}.yaml", "w"), sort_keys=False)
print(f"{O}/s8_{S8}.yaml")
