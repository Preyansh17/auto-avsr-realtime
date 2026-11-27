"""A21 step 10: LTX-2.5 audio-to-video gate generation (README A21, gate G5). ltx env, one GPU, model loaded once.
Patient first frame (a21/gate/frames) + the gate prompt + Higgs driving audio (a21/drive/final, exact whisper match);
video generated, audio frozen and copied into the mp4. Frame count follows the audio length (repository rule).
usage: ltx_a2v_gate.py --seed 1. Mirrors ltx_pipelines.a2vid_two_stage.main(); repository default sampler (not tuned)."""
import argparse, json, os, sys, time

SV = "/scratch/pa2753/synvid"; M = f"{SV}/models/ltx-2.5"; G = os.environ.get("A21_G", f"{SV}/a21/ltx_a2v")
SET = dict(generator="LTX-2.5 22B dev + distilled LoRA, A2VidPipelineTwoStage", repo_commit="4f52161", height=768, width=768,
           frame_rate=25, image_frame_idx=0, image_strength=1.0, frames="from driving audio length", seeds=[1], audio="a21/drive/final (Higgs, rate-matched, exact whisper match)",
           sampler="repository defaults", files=dict(
               transformer="diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors",
               text_encoder="text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
               video_vae="vae/ltx-2.5-video-vae-bf16.safetensors", audio_vae="vae/ltx-2.5-audio-vae-bf16.safetensors",
               distilled_lora="loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors",
               upsampler="latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"))
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--retry", action="store_true")
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--extra", default=os.environ.get("LTX_EXTRA", ""))
a = ap.parse_args()
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
os.makedirs(f"{G}/raw", exist_ok=True)
IT = os.environ.get("A21_ITEMS", f"{SV}/a21/gate"); items = jl(f"{IT}/items.jsonl")
if a.retry:
    ok = {r["sid"] for r in jl(f"{G}/check.jsonl") if r["ok"]}; items = [it for it in items if it["sid"] not in ok]
items = [it for it in items if not os.path.exists(f"{G}/raw/{it['sid']}_s{a.seed}.mp4")]
drv = {r["sid"]: r for r in jl(f"{SV}/a21/drive/drive.jsonl")}
# the LTX audio VAE takes 2-channel input: feed a stereo copy (same samples on both channels) of each mono driving clip
import subprocess
os.makedirs(f"{G}/audio_st", exist_ok=True)
for sid, r in drv.items():
    st = f"{G}/audio_st/{sid}.wav"
    if not os.path.exists(st):
        subprocess.run([f"{SV}/envs/latentsync/bin/ffmpeg", "-loglevel", "error", "-y", "-i", r["wav"], "-ac", "2", st], check=True)
items = [dict(it, audio=f"{G}/audio_st/{it['sid']}.wav", audio_sec=drv[it["sid"]]["sec"]) for it in items if it["sid"] in drv]
if a.limit:
    items = items[: a.limit]
F = SET["files"]
BASE = ["--transformer-path", f"{M}/{F['transformer']}", "--text-encoder-path", f"{M}/{F['text_encoder']}",
        "--video-vae-path", f"{M}/{F['video_vae']}", "--audio-vae-path", f"{M}/{F['audio_vae']}",
        "--distilled-lora", f"{M}/{F['distilled_lora']}", "--spatial-upsampler-path", f"{M}/{F['upsampler']}",
        "--height", str(SET["height"]), "--width", str(SET["width"]), "--frame-rate", str(SET["frame_rate"])] + a.extra.split()
SET["extra_args"] = a.extra; SET["prompt_template"] = json.load(open(f"{IT}/prep.json"))["template"]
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
import ltx_pipelines.a2vid_two_stage as T


def parse(it):
    out = f"{G}/raw/{it['sid']}_s{a.seed}.mp4"
    sys.argv = ["a2vid_two_stage"] + BASE + ["--prompt", it["prompt"], "--image", it["first_frame"], "0", "1.0", "--seed", str(a.seed),
                                             "--audio-path", it["audio"], "--audio-max-duration", str(it["audio_sec"]), "--output-path", out + ".tmp.mp4"]
    params = T.resolve_cli_params()
    parser = T.add_chunk_layout_args(T.add_keyframe_decode_arg(T.add_generated_keyframes_arg(T.build_a2vid_arg_parser(params))))
    return parser.parse_args(), out


# the repository's main() runs under @torch.inference_mode(); do the same (CPU offload fails without it)
@torch.inference_mode()
def run():
    args, _ = parse(items[0])
    pipeline = T.A2VidPipelineTwoStage(
        model_paths=args.model_paths, distilled_lora=args.distilled_lora, spatial_upsampler_path=args.spatial_upsampler_path,
        loras=tuple(args.lora) if args.lora else (), quantization=args.quantization, compilation_config=args.compile,
        offload_mode=args.offload_mode, prompt_enhancer_gemma_root=args.prompt_enhancer_gemma_root,
        diffvae_optimization=args.diffvae_optimization)
    for it in items:
        t0 = time.time(); args, out = parse(it)
        hdr = T.resolve_hdr_color_space(images=args.images, hdr=args.hdr)
        video_marker, _ = T.markers_from_args(args, device=T.get_device(), color_space=hdr)
        vg = T.MultiModalGuiderParams(cfg_scale=args.video_cfg_guidance_scale, stg_scale=args.video_stg_guidance_scale,
                                      rescale_scale=args.video_rescale_scale, modality_scale=args.a2v_guidance_scale,
                                      skip_step=args.video_skip_step, stg_blocks=args.video_stg_blocks)
        chunks, nf, _ = pipeline.stream_chunks(
            prompt=args.prompt, negative_prompt=args.negative_prompt, seed=args.seed, height=args.height, width=args.width,
            num_frames=None, frame_rate=args.frame_rate, num_inference_steps=args.num_inference_steps, video_guider_params=vg,
            images=args.images, vae_dtype=T.vae_dtype_for_hdr(hdr, torch.bfloat16), color_space=hdr, tiling_config=T.AUTO_TILING,
            enhance_prompt=args.enhance_prompt, enhance_static_cache=args.enhance_static_cache, audio_path=args.audio_path,
            audio_start_time=args.audio_start_time, audio_max_duration=args.audio_max_duration, max_batch_size=args.max_batch_size,
            chunk_config=T.chunk_config_from_args(args), generated_keyframes=args.num_generated_keyframes,
            decode_with_keyframes=args.decode_with_keyframes)
        T.encode_media_segments(chunks, fps=args.frame_rate, output_path=args.output_path, video_chunks_number=None, color_space=hdr,
                                video_marker=video_marker)
        os.replace(args.output_path, out)
        print(json.dumps(dict(sid=it["sid"], seed=a.seed, frames=nf, sec=round(time.time() - t0, 1))), flush=True)


run()
