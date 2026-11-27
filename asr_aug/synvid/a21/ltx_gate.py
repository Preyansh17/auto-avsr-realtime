"""A21 step 1: LTX-2.5 text-to-video gate generation (README A21, gate G5). ltx env, one GPU, model loaded once.
Patient first frame (a21/gate/frames) + fixed prompt with the sentence quoted as speech; joint video + audio out.
usage: ltx_gate.py --seed 1            every sentence without a seed-1 clip
       ltx_gate.py --seed 2 --retry    only sentences with no label-verified attempt in check.jsonl
Mirrors ltx_pipelines.ti2vid_two_stages.main(); sampler settings are the repository defaults (not tuned)."""
import argparse, json, os, sys, time

SV = "/scratch/pa2753/synvid"; M = f"{SV}/models/ltx-2.5"; G = os.environ.get("A21_G", f"{SV}/a21/ltx")
SET = dict(generator="LTX-2.5 22B dev + distilled LoRA, TI2VidTwoStagesPipeline", repo_commit="4f52161", height=768, width=768,
           frame_rate=25, image_frame_idx=0, image_strength=1.0, frames="8*ceil(25*(0.45*words+1.0)/8)+1", seeds=[1, 2],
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
if a.limit:
    items = items[: a.limit]
F = SET["files"]
BASE = ["--transformer-path", f"{M}/{F['transformer']}", "--text-encoder-path", f"{M}/{F['text_encoder']}",
        "--video-vae-path", f"{M}/{F['video_vae']}", "--audio-vae-path", f"{M}/{F['audio_vae']}",
        "--distilled-lora", f"{M}/{F['distilled_lora']}", "--spatial-upsampler-path", f"{M}/{F['upsampler']}",
        "--height", str(SET["height"]), "--width", str(SET["width"]), "--frame-rate", str(SET["frame_rate"])] + a.extra.split()
SET["extra_args"] = a.extra; SET["prompt_prefix"] = os.environ.get("A21_PROMPT_PREFIX", ""); SET["prompt_template"] = json.load(open(f"{IT}/prep.json"))["template"]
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
import ltx_pipelines.ti2vid_two_stages as T


def parse(it):
    out = f"{G}/raw/{it['sid']}_s{a.seed}.mp4"
    sys.argv = ["ti2vid_two_stages"] + BASE + ["--prompt", os.environ.get("A21_PROMPT_PREFIX", "") + it["prompt"], "--image", it["first_frame"], "0", "1.0", "--seed", str(a.seed),
                                               "--num-frames", str(it["frames_8k1"]), "--output-path", out + ".tmp.mp4"]
    params = T.resolve_cli_params()
    parser = T.add_chunk_layout_args(T.add_keyframe_decode_arg(T.add_generated_keyframes_arg(
        T.default_2_stage_arg_parser(params=params, supports_auto_duration=True))))
    parser.add_argument("--refine-audio", action="store_true")
    return parser.parse_args(), out


# the repository's main() runs under @torch.inference_mode(); do the same (CPU offload fails without it)
@torch.inference_mode()
def run():
    args, _ = parse(items[0])
    pipeline = T.TI2VidTwoStagesPipeline(
        model_paths=args.model_paths, distilled_lora=args.distilled_lora, spatial_upsampler_path=args.spatial_upsampler_path,
        loras=tuple(args.lora) if args.lora else (), quantization=args.quantization, compilation_config=args.compile,
        offload_mode=args.offload_mode, prompt_enhancer_gemma_root=args.prompt_enhancer_gemma_root,
        diffvae_optimization=args.diffvae_optimization)
    for it in items:
        t0 = time.time(); args, out = parse(it)
        hdr = T.resolve_hdr_color_space(images=args.images, hdr=args.hdr)
        video_marker, audio_marker = T.markers_from_args(args, device=T.get_device(), color_space=hdr)
        vg = T.MultiModalGuiderParams(cfg_scale=args.video_cfg_guidance_scale, stg_scale=args.video_stg_guidance_scale,
                                      rescale_scale=args.video_rescale_scale, modality_scale=args.a2v_guidance_scale,
                                      skip_step=args.video_skip_step, stg_blocks=args.video_stg_blocks)
        ag = T.MultiModalGuiderParams(cfg_scale=args.audio_cfg_guidance_scale, stg_scale=args.audio_stg_guidance_scale,
                                      rescale_scale=args.audio_rescale_scale, modality_scale=args.v2a_guidance_scale,
                                      skip_step=args.audio_skip_step, stg_blocks=args.audio_stg_blocks)
        chunks, _, _ = pipeline.stream_chunks(
            prompt=args.prompt, negative_prompt=args.negative_prompt, seed=args.seed, height=args.height, width=args.width,
            num_frames=args.num_frames, frame_rate=args.frame_rate, num_inference_steps=args.num_inference_steps,
            video_guider_params=vg, audio_guider_params=ag, images=args.images, vae_dtype=T.vae_dtype_for_hdr(hdr, torch.bfloat16),
            color_space=hdr, enhance_prompt=args.enhance_prompt, enhance_static_cache=args.enhance_static_cache,
            max_batch_size=args.max_batch_size, tiling_config=T.AUTO_TILING, generated_keyframes=args.num_generated_keyframes,
            decode_with_keyframes=args.decode_with_keyframes, chunk_config=T.chunk_config_from_args(args), refine_audio=args.refine_audio)
        T.encode_media_segments(chunks, fps=args.frame_rate, output_path=args.output_path, video_chunks_number=None, color_space=hdr,
                                video_marker=video_marker, audio_marker=audio_marker)
        os.replace(args.output_path, out)
        print(json.dumps(dict(sid=it["sid"], seed=a.seed, frames=it["frames_8k1"], sec=round(time.time() - t0, 1))), flush=True)


run()
