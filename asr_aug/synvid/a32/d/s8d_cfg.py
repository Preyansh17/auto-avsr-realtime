"""PLAN 8.4.3 S8d trainer config (copy of a26/s8c_cfg.py, paths a32/d/s8d). Original: PLAN 7.26 G1 (S8c) trainer config: a24/s8_cfg.py S8=iphone (A21 vidonly recipe: rank 32, attn1/attn2/video-FFN, no audio,
first-frame p 1.0, lr 1e-4 linear, 2,000 steps, checkpoints every 500) with only the data root / dataset file changed to the
corrected-crop clips. -> a26/s8c/s8c.yaml, output a26/s8c/train (resumes from its own checkpoints)."""
import glob, yaml

SV = "/scratch/pa2753/synvid"; O = f"{SV}/a32/d/s8d"
c = yaml.safe_load(open(f"{SV}/a21/lora/a21_lora_vidonly.yaml"))
c["training_strategy"]["data"].update(preprocessed_data_root=f"{O}/pre", dataset_file=f"{O}/dataset_s8d.jsonl")
OUT = f"{O}/train"
c["checkpoints"].update(load_checkpoint=f"{OUT}/checkpoints" if glob.glob(f"{OUT}/checkpoints/step_*") else None)
c["output_dir"] = OUT; c["allow_stale_preprocessed"] = True
# identical to a24/s8/s8_iphone.yaml except these keys (checked by s8c_train.sbatch)
yaml.safe_dump(c, open(f"{O}/s8d.yaml", "w"), sort_keys=False)
print(f"{O}/s8d.yaml")
