"""A21 step 6: write the LTX-2.5 I2V LoRA trainer config from the shipped configs/i2v_lora.yaml (README A21 "Step 6 design"
and "Step 6 exploratory sweep").
Base (VAR unset): changed from the shipped file only in model paths (LTX-2.5 split pack), data paths, buckets 768x768 x
{25, 33, ..., 169} frames, lora_trigger, in-training validation off, checkpoints every 500 steps (full state, resume from
latest), output dir. Everything else as shipped (rank 32, alpha 32, attention-only targets, lr 1e-4 linear, 2,000 steps,
batch 1, first-frame probability 0.5, bf16). -> a21/lora/a21_lora.yaml, a21/lora/train
Sweep variants (env VAR), one change each from base except vidonly; -> a21/lora/a21_lora_<VAR>.yaml, a21/lora/train_<VAR>:
  lowlr   learning rate 2e-5
  vidonly video only: no audio block (audio latents unused, no audio loss), video-branch targets attn1 / attn2 / video
          FFN (shipped video-only list, configs/v2v_ic_lora.yaml), first-frame probability 1.0 (as used at generation)
  r128ff  rank 128, alpha 128, shipped attention targets + video FFN (ff.net.0.proj, ff.net.2)
  c70     data: square crop side 0.7 x min(W, H) (dataset_c70.jsonl, precomputed_c70, validation frame from gate_c70)"""
import glob, json, os, yaml

SV = "/scratch/pa2753/synvid"; M = f"{SV}/models/ltx-2.5"; O = f"{SV}/a21/lora"
VAR = os.environ.get("VAR", ""); assert VAR in ("", "lowlr", "vidonly", "r128ff", "c70"), VAR
SUF = f"_{VAR}" if VAR else ""; DSUF = "_c70" if VAR == "c70" else ""
OUT = f"{O}/train{SUF}"
c = yaml.safe_load(open(f"{SV}/ext/LTX-2/packages/ltx-trainer/configs/i2v_lora.yaml"))
ts = c["training_strategy"]
ts["model"].update(model_path=f"{M}/diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors",
                   video_vae_path=f"{M}/vae/ltx-2.5-video-vae-bf16.safetensors",
                   audio_vae_path=f"{M}/vae/ltx-2.5-audio-vae-bf16.safetensors",
                   text_encoder_path=f"{M}/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors")
ts["data"].update(preprocessed_data_root=f"{O}/precomputed{DSUF}", dataset_file=f"{O}/dataset{DSUF}.jsonl",
                  resolution_buckets=[[768, 768, f] for f in range(25, 170, 8)], lora_trigger="semg3person",
                  num_dataloader_workers=4)
it0 = json.loads(open(f"{SV}/a21/gate{DSUF}/items.jsonl").readline())  # one sample kept so the schema validates; never run
ts["validation"]["samples"] = [dict(prompt="semg3person " + it0["prompt"], conditions=[dict(type="first_frame", image_or_video=it0["first_frame"])])]
ts["validation"]["video_dims"] = [768, 768, 121]
if VAR == "lowlr":
    ts["optimizer"]["learning_rate"] = 2e-5
elif VAR == "vidonly":
    ts.pop("audio", None)
    ts["lora"]["target_modules"] = [f"{a}.{p}" for a in ("attn1", "attn2") for p in ("to_k", "to_q", "to_v", "to_out.0")] + ["ff.net.0.proj", "ff.net.2"]
    for cond in ts["video"]["conditions"]:
        if cond["type"] == "first_frame":
            cond["probability"] = 1.0
    ts["validation"]["generate_audio"] = False
    # shares base's precomputed data (same video latents and captions); its manifest also lists audio latents, which
    # this run does not use -> fingerprint mismatch on that unused source only
    c["allow_stale_preprocessed"] = True
elif VAR == "r128ff":
    ts["lora"].update(rank=128, alpha=128)
    ts["lora"]["target_modules"] = list(ts["lora"]["target_modules"]) + ["ff.net.0.proj", "ff.net.2"]
c["validation"]["interval"] = None
# Preemptible partition: resume from the latest checkpoint after a requeue (full state = optimizer too). The base run's
# step-500 checkpoint was saved with minimal state (optimizer restarted fresh from it).
c["checkpoints"].update(interval=500, keep_last_n=-1, save_training_state="full",
                        load_checkpoint=f"{OUT}/checkpoints" if glob.glob(f"{OUT}/checkpoints/step_*") else None)
c["output_dir"] = OUT
c["wandb"]["enabled"] = False
yaml.safe_dump(c, open(f"{O}/a21_lora{SUF}.yaml", "w"), sort_keys=False)
print(f"{O}/a21_lora{SUF}.yaml")
