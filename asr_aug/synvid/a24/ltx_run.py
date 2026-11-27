"""A24 LTX-2.5 zero-shot generation with one knob changed (PLAN.md 7.3 / 7.5). Generalises a21/ltx_gate.py (same defaults).
ltx env, one GPU, model loaded once. Output <A21_G>/raw/<sid>_s<seed>.mp4 (+ settings.json), same layout as ltx_gate.py.
Env knobs (unset = the G5 gate setting):
  PIPE=two|one|hq            TI2VidTwoStagesPipeline (G5) | TI2VidOneStagePipeline | TI2VidTwoStagesHQPipeline
  A21_SIDE=768               output height = width (two-stage: stage 1 runs at SIDE/2)
  A21_DOWNSCALE=768          if set and != SIDE: the output mp4 is rescaled to this side (audio copied) before devcrop
  A21_FPS=25                 frame rate; frames = 8*ceil(fps*(0.45*words+1)/8)+1 when fps != 25 (else items' frames_8k1)
  A21_AUTO_DUR="1 10"        DurationHead picks the length (clamped to [min,max] s); --num-frames omitted
  A21_NEG=<text>             negative prompt (default: repo DEFAULT_NEGATIVE_PROMPT)
  A21_IMAGE_CRF=<int>        H.264 CRF of the first-frame conditioning (default 18 = model default)
  A21_DLORA_STRENGTH=<f>     distilled LoRA strength (two-stage: stage 2 only)
  A21_PROMPT_PREFIX, LTX_EXTRA (plain extra CLI args), A21_ITEMS (items dir)
Per item: "guides": [[png, frame_idx, strength], ...] -> extra --image <png> <idx> <strength> guide (K7);
          "prompt" may be rewritten per variant by s5_items.py."""
import argparse, json, math, os, subprocess, sys, time

SV = os.environ.get("SYNVID_ROOT", "/scratch/pa2753/synvid"); M = f"{SV}/models/ltx-2.5"; G = os.environ["A21_G"]
FFMPEG = f"{SV}/envs/latentsync/bin/ffmpeg"
E = lambda k, d=None: os.environ.get(k, d) or d
PIPE = E("PIPE", "two"); SIDE = int(E("A21_SIDE", "768")); FPS = float(E("A21_FPS", "25")); DOWN = E("A21_DOWNSCALE")
AUTO = E("A21_AUTO_DUR"); NEG = E("A21_NEG"); CRF = E("A21_IMAGE_CRF"); DLS = E("A21_DLORA_STRENGTH")
F = dict(transformer="diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors",
         text_encoder="text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
         video_vae="vae/ltx-2.5-video-vae-bf16.safetensors", audio_vae="vae/ltx-2.5-audio-vae-bf16.safetensors",
         distilled_lora="loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors",
         upsampler="latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
         duration_head="model_patches/ltx-2.5-duration-head-bf16.safetensors")
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--retry", action="store_true")
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
os.makedirs(f"{G}/raw", exist_ok=True)
IT = E("A21_ITEMS", f"{SV}/a21/gate"); items = jl(f"{IT}/items.jsonl")
if a.retry:
    ok = {r["sid"] for r in jl(f"{G}/check.jsonl") if r["ok"]}; items = [it for it in items if it["sid"] not in ok]
items = [it for it in items if not os.path.exists(f"{G}/raw/{it['sid']}_s{a.seed}.mp4")][: a.limit or None]

BASE = ["--transformer-path", f"{M}/{F['transformer']}", "--text-encoder-path", f"{M}/{F['text_encoder']}",
        "--video-vae-path", f"{M}/{F['video_vae']}", "--audio-vae-path", f"{M}/{F['audio_vae']}",
        "--height", str(SIDE), "--width", str(SIDE), "--frame-rate", str(FPS)]
if PIPE in ("two", "hq"):
    BASE += ["--distilled-lora", f"{M}/{F['distilled_lora']}"] + ([DLS] if DLS else []) + ["--spatial-upsampler-path", f"{M}/{F['upsampler']}"]
if AUTO:
    BASE += ["--duration-head-path", f"{M}/{F['duration_head']}", "--auto-duration"] + AUTO.split()
if NEG:
    BASE += ["--negative-prompt", NEG]
BASE += E("LTX_EXTRA", "").split()
SET = dict(pipe=PIPE, side=SIDE, fps=FPS, downscale=DOWN, auto_duration=AUTO, negative_prompt=NEG, image_crf=CRF,
           distilled_lora_strength=DLS, extra=E("LTX_EXTRA", ""), prompt_prefix=E("A21_PROMPT_PREFIX", ""), items=IT, base_args=BASE)
if not os.path.exists(f"{G}/settings.json"):
    json.dump(SET, open(f"{G}/settings.json", "w"), indent=1)
print(json.dumps(dict(todo=len(items), seed=a.seed, retry=a.retry, pipe=PIPE)), flush=True)
if not items:
    sys.exit(0)

import logging, torch
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")  # logs K10 "Enhanced prompt: ..."
try:
    import torch._native.triton_utils as _tu
    _tu.deregister_op_overrides()
except Exception as e:
    print("triton override switch not applied:", e, flush=True)
if PIPE == "two":
    import ltx_pipelines.ti2vid_two_stages as T
elif PIPE == "one":
    import ltx_pipelines.ti2vid_one_stage as T
else:
    import ltx_pipelines.ti2vid_two_stages_hq as T
from ltx_pipelines.utils import args as A
from ltx_pipelines.utils.constants import LTX_2_3_HQ_PARAMS


def frames_for(it):
    if FPS == 25:
        return it["frames_8k1"]
    return 8 * math.ceil(FPS * (0.45 * it["words"] + 1.0) / 8) + 1


def parse(it):
    out = f"{G}/raw/{it['sid']}_s{a.seed}.mp4"
    img = ["--image", it["first_frame"], "0", "1.0"] + ([CRF] if CRF else [])
    for g in it.get("guides", []):
        img += ["--image", g[0], str(g[1]), str(g[2]), "guide"]
    nf = [] if AUTO else ["--num-frames", str(frames_for(it))]
    sys.argv = ["ltx"] + BASE + ["--prompt", E("A21_PROMPT_PREFIX", "") + it["prompt"], "--seed", str(a.seed),
                                 "--output-path", out + ".tmp.mp4"] + img + nf
    if PIPE == "two":
        p = A.add_chunk_layout_args(A.add_keyframe_decode_arg(A.add_generated_keyframes_arg(
            A.default_2_stage_arg_parser(params=A.resolve_cli_params(), supports_auto_duration=True))))
        p.add_argument("--refine-audio", action="store_true")
    elif PIPE == "one":
        p = A.add_keyframe_decode_arg(A.add_generated_keyframes_arg(A.default_1_stage_arg_parser(params=A.resolve_cli_params(), supports_auto_duration=True)))
    else:
        p = A.add_keyframe_decode_arg(A.add_generated_keyframes_arg(A.hq_2_stage_arg_parser(params=LTX_2_3_HQ_PARAMS, supports_auto_duration=True)))
    return p.parse_args(), out


def guiders(args):
    vg = T.MultiModalGuiderParams(cfg_scale=args.video_cfg_guidance_scale, stg_scale=args.video_stg_guidance_scale,
                                  rescale_scale=args.video_rescale_scale, modality_scale=args.a2v_guidance_scale,
                                  skip_step=args.video_skip_step, stg_blocks=args.video_stg_blocks)
    ag = T.MultiModalGuiderParams(cfg_scale=args.audio_cfg_guidance_scale, stg_scale=args.audio_stg_guidance_scale,
                                  rescale_scale=args.audio_rescale_scale, modality_scale=args.v2a_guidance_scale,
                                  skip_step=args.audio_skip_step, stg_blocks=args.audio_stg_blocks)
    return vg, ag


@torch.inference_mode()
def run():
    args, _ = parse(items[0])
    common = dict(model_paths=args.model_paths, loras=tuple(args.lora) if args.lora else (), quantization=args.quantization,
                  compilation_config=args.compile, offload_mode=args.offload_mode,
                  prompt_enhancer_gemma_root=args.prompt_enhancer_gemma_root, diffvae_optimization=args.diffvae_optimization)
    if PIPE == "two":
        pipe = T.TI2VidTwoStagesPipeline(distilled_lora=args.distilled_lora, spatial_upsampler_path=args.spatial_upsampler_path, **common)
    elif PIPE == "one":
        pipe = T.TI2VidOneStagePipeline(**common)
    else:
        pipe = T.TI2VidTwoStagesHQPipeline(distilled_lora=args.distilled_lora, spatial_upsampler_path=args.spatial_upsampler_path,
                                           distilled_lora_strength_stage_1=args.distilled_lora_strength_stage_1,
                                           distilled_lora_strength_stage_2=args.distilled_lora_strength_stage_2, **common)
    for it in items:
        t0 = time.time(); args, out = parse(it)
        hdr = T.resolve_hdr_color_space(images=args.images, hdr=args.hdr)
        vm, am = T.markers_from_args(args, device=T.get_device(), color_space=hdr)
        vg, ag = guiders(args)
        kw = dict(prompt=args.prompt, negative_prompt=args.negative_prompt, seed=args.seed, height=args.height, width=args.width,
                  num_frames=args.num_frames, frame_rate=args.frame_rate, num_inference_steps=args.num_inference_steps,
                  video_guider_params=vg, audio_guider_params=ag, images=args.images, vae_dtype=T.vae_dtype_for_hdr(hdr, torch.bfloat16),
                  color_space=hdr, enhance_prompt=args.enhance_prompt, enhance_static_cache=args.enhance_static_cache,
                  max_batch_size=args.max_batch_size, tiling_config=T.AUTO_TILING, generated_keyframes=args.num_generated_keyframes,
                  decode_with_keyframes=args.decode_with_keyframes)
        if PIPE == "two":
            chunks, _, _ = pipe.stream_chunks(**kw, chunk_config=T.chunk_config_from_args(args), refine_audio=args.refine_audio)
            T.encode_media_segments(chunks, fps=args.frame_rate, output_path=args.output_path, video_chunks_number=None,
                                    color_space=hdr, video_marker=vm, audio_marker=am)
        else:
            r = pipe(**kw)
            T.encode_video(video=r.video, fps=args.frame_rate, audio=r.audio, output_path=args.output_path,
                           video_chunks_number=T.get_video_chunks_number(r.num_frames, r.tiling_config), color_space=hdr,
                           video_marker=vm, audio_marker=am)
        if DOWN and int(DOWN) != SIDE:
            subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-i", args.output_path, "-vf", f"scale={DOWN}:{DOWN}:flags=area",
                            "-c:v", "libx264", "-crf", "19", "-preset", "veryfast", "-c:a", "copy", out + ".ds.mp4"], check=True)
            os.replace(out + ".ds.mp4", out); os.remove(args.output_path)
        else:
            os.replace(args.output_path, out)
        print(json.dumps(dict(sid=it["sid"], seed=a.seed, sec=round(time.time() - t0, 1))), flush=True)


run()
