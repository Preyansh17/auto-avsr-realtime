# How our LTX-2.5 LoRA was set up, and why it may have hurt (PLAN.md 7.3 S7, 2026-11-23)

Written so the choices can be checked by hand. Sources: `/scratch/pa2753/synvid/a21/lora/a21_lora*.yaml` (config used),
`asr_aug/synvid/a21/a21_lora_data.py` / `a21_lora_cfg.py` (data + config builder), LTX-2 trainer docs
(`ext/LTX-2/packages/ltx-trainer/docs/configuration-reference.md`, `training-modes.md`), S1 audit (PLAN.md 7.6).

## What is being trained

LTX-2.5 is a 22B diffusion transformer that generates **video latents and audio latents together**. Each block has:

| module (name in config) | what it does |
|---|---|
| `attn1` | video tokens attend to each other (motion, appearance over time) |
| `attn2` | video tokens attend to the **text** (prompt) embedding |
| `audio_attn1` / `audio_attn2` | audio self-attention / audio attends to text |
| `audio_to_video_attn` | video attends to audio (this is where lip sync comes from) |
| `video_to_audio_attn` | audio attends to video |
| `ff`, `audio_ff` | per-token feed-forward layers |

A LoRA adds a small trainable low-rank matrix (rank r) next to chosen linear layers; the 22B base weights stay frozen.
The **text encoder (Gemma 4 12B) and the VAEs are frozen** and run once in preprocessing: captions become fixed embeddings
(`precomputed/conditions`), clips become latents (`precomputed/latents`, `audio_latents`).

## The two configs we ran

| setting | base run (`a21_lora.yaml`) | `vidonly` (best sweep variant) | what it means |
|---|---|---|---|
| targets | `to_q, to_k, to_v, to_out.0` = **every** attention layer above (video, text, audio, both cross-modal) | `attn1.*`, `attn2.*`, `ff.net.0.proj`, `ff.net.2` (video self-attn, video-text attn, video FFN) | which layers learn |
| rank / alpha / dropout | 32 / 32 / 0 | same | adapter capacity; alpha/rank = 1 scales the update |
| audio | generated (TTS audio target, in the loss) | not used | base run also learns to make audio |
| first-frame condition | probability 0.5 | 1.0 | in half (all) of the steps the first latent frame is given clean and excluded from the loss: teaches image-to-video |
| loss | flow-matching prediction error on all noisy video (+audio) latent tokens, uniform over the frame | same | **no extra weight on the mouth**; the mouth is a few % of the pixels |
| noise levels | `shifted_logit_normal`, video and audio share one sigma | n/a | standard recipe |
| optimiser | AdamW, lr 1e-4, linear decay, 2,000 steps, batch 1, grad clip 1.0, bf16, gradient checkpointing | same | shipped recipe |
| resolution | **768x768**, buckets of 25-169 frames, 25 fps | same | training scale |
| caption | `semg3person` + the gate prompt with the transcript quoted (same template every clip) | same | only the quoted sentence differs between clips |
| data | 725 pool clips (heldout30 excluded): real 45, s3 218, s3ov 217, v34 245; 768 square crop round the mouth of the raw frame | same clips | 157 dropped by the TTS-audio filters |
| audio target | Higgs TTS of the transcript, retimed piecewise onto the patient's video-CTC word timings | none | the patient's own audio is unusable |

## How text conditioning works

The prompt is embedded once by the frozen Gemma encoder. In every block, video tokens attend to that embedding through
`attn2` (and audio tokens through `audio_attn2`). Generation follows it through classifier-free guidance (CFG 3.0 for
video): the model is run with and without the prompt and pushed away from the unconditioned (negative-prompt) result.
Because every caption uses the same template, the LoRA can only learn "this person, saying *this sentence*" through the
quoted words; the trigger word `semg3person` marks the identity.

At generation the LoRA is applied **in stage 1 (384x384) and again in stage 2 (768x768, together with the distilled
LoRA)**. It was trained only at 768.

## Why every LoRA made mouths less readable: hypotheses, with the evidence we have

| # | hypothesis | evidence so far | test |
|---|---|---|---|
| 1 | **Smaller face.** LoRA outputs frame the face smaller: mouth 98-102 px vs 115 px zero-shot (devcrop scale 0.42-0.44 vs 0.39). Fewer mouth pixels -> less readable, and lower "sharpness" by the face-size confound | S1 table (PLAN 7.6) | S8 with crops matched to the gate framing; compare mouth px |
| 2 | **Scale mismatch.** Trained at 768, applied at 384 in stage 1 where motion is decided | config + pipeline code | K1(b) two-stage with stage 1 at 768, LoRA on and off |
| 3 | **TTS audio through cross-attention.** Base run learns to sync the mouth to retimed TTS audio, not to the patient | vidonly (no audio) was the best variant (0.401 vs 0.459) | S8 uses vidonly |
| 4 | **Mixed devices / framings.** MacBook landscape and iPhone portrait crops in one set; contrast and face size differ (S2) | S2 table | S8(b) iPhone-only |
| 5 | **No mouth-focused signal.** Loss is uniform over the frame; 725 short clips mostly teach appearance (face, lighting) | general | not planned; possible later: a mouth-region `spatial_crop`/`mask` condition or the lip-reader loss of 6b |
| 6 | **Over-fitting the recipe.** 2,000 steps at 1e-4 on 725 clips; strength 0.5 at inference was better than 1.0 | sweep (0.346 at w 0.5 vs 0.459 at w 1.0) | checkpoints 500/1000 kept for S8 |

## What can be changed (fine-tuning side)
targets (which branches), rank/alpha, lr/steps, first-frame probability, audio on/off, training resolution and buckets,
crop/framing of the training clips, data subset, caption wording, and conditions (`first_frame`, `prefix`, `suffix`,
`spatial_crop`, `mask`, `reference` for IC-LoRA). Inference side: LoRA strength per stage, plus every knob in
`synvid-pipeline-map-2026-11-22.md`.
