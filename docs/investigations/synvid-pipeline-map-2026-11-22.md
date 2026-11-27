# Synthetic video pipeline map: from LTX-2.5 generation to the USR 2.0 WER (2026-11-22)

What happens to one generated clip, stage by stage, with every setting that can change the result.
"Ours" = what the A21 gate actually ran; "default" = the value of the code we call when we pass nothing.
Values read from the code on torch (LTX-2 repo commit `4f52161`, checkpoint metadata `model_version 2.5.0`) and
from this repo. Suspicion: **high** = plausibly behind the contrast / speed / articulation problems, worth a test;
low = unlikely to matter. Nothing here has been tested yet; it is a list of knobs, not findings.

```mermaid
flowchart TD
    accTitle: LTX-2.5 to USR 2.0 WER pipeline
    accDescr: Ten stages from first frame to WER. Coral stages are suspected of hurting results; gray ones are probably fine.
    s1["1 First frame<br/>s3 MacBook clip, 768 crop"] --> s2["2 Prompt<br/>calm pace + default negative prompt"]
    s2 --> s3["3 Length and fps<br/>0.45 s/word + 1 s, 25 fps"]
    s3 --> s4["4 LTX stage 1<br/>384x384, 30 steps"]
    s4 --> s5["5 LTX stage 2<br/>x2 upsampler, 3 steps"]
    s5 --> s6["6 Decode and encode<br/>mp4 CRF 19 + audio"]
    s6 --> s7["7 Whisper label check<br/>audio only"]
    s7 --> s8["8 devcrop<br/>96x96 grey mouth"]
    real(["Real clips (raw source)"]) --> s8
    s8 --> s9["9 Judge clip<br/>mp4 CRF 12"]
    s9 --> s10["10 USR 2.0 Huge zero-shot<br/>transcript, WER"]
    classDef high fill:#FAECE7,stroke:#D85A30,color:#4A1B0C
    classDef ok fill:#F1EFE8,stroke:#888780,color:#2C2C2A
    class s1,s2,s3,s4,s5,s8,s10 high
    class s6,s7,s9,real ok
```
Real reference clips take only steps 8-11, starting from the raw source video.

## 1. Source clip and first frame (`asr_aug/synvid/a21/a21_gate_prep.py`)

| setting | ours | alternatives | suspicion |
|---|---|---|---|
| which clip gives the first frame | frame 0 of a seeded **s3** training clip (all 30 are s3 = MacBook, 1920x1080, ~29.8 fps variable) | iPhone v34 / real clips (1080x1920, 30 fps, closer to in-home) | **high** (contrast/detail; real reference is 17 MacBook / 13 iPhone) |
| which frame | frame 0 (often mouth closed, pre-speech) | a mid-clip frame, or the sharpest frame | medium |
| crop | square of side min(W, H) centred on the mouth, **clamped to the frame** (mouth can end up off-centre, e.g. `a_00` mouth at y 262 of 1080) | centre the face; side ~0.7 tested (A21 c70: worse) | medium |
| resize | 1080 -> 768, Lanczos | 1024 or 1536 output (see stage 4) | medium |
| file | PNG (lossless) | | low |

## 2. Prompt (`a21_gate_prep.py` TEMPLATE, `ltx_gate.py`)

| setting | ours | default | suspicion |
|---|---|---|---|
| positive prompt | fixed template: "close-up, front-facing ... speaking clearly at a **calm, natural pace**. The person says: "<sentence>" ... head stays still ..." | none (required) | **high**: "calm" may slow speech; nothing asks for large mouth movement |
| negative prompt | **repo default, never changed** (`utils/constants.py` DEFAULT_NEGATIVE_PROMPT) | same | **high**: it includes **"exaggerated expressions"** (pushes against the patient's large articulation), "speech_ending_short", "awkward pauses", "incorrect timing" (may favour continuous, stretched speech) and "low contrast, blurry" (good) |
| prompt enhancer (Gemma rewrites the prompt) | off | off | low |
| LoRA trigger prefix | none zero-shot; `semg3person ` with LoRA | | n/a |

## 3. Clip length and frame rate

| setting | ours | default / available | suspicion |
|---|---|---|---|
| number of frames | `8*ceil(25*(0.45*words + 1.0)/8)+1` (our rule; ~2x what real speech needs) | LTX-2.5 has a **DurationHead** (auto-duration from the prompt) in code; its weights are **not downloaded**, so we always force the length | **high** (A22/A23: LTX fills whatever length we give it; shorter = faster but less readable) |
| frame rate | 25 fps | model default 24 fps | medium (also sets the generated audio length) |

## 4. LTX-2.5 sampling (`ltx_pipelines/ti2vid_two_stages.py`, params `LTX_2_4_PARAMS`, since the checkpoint says 2.5.0)

| setting | ours | default | suspicion |
|---|---|---|---|
| pipeline | `TI2VidTwoStagesPipeline` | also in the repo: `ti2vid_one_stage`, `ti2vid_two_stages_hq` (res2s sampler, 15 steps, STG off), `distilled` | **high** |
| stage 1 resolution | **384x384** (= our 768 / 2): all motion, incl. the mouth, is decided here | `stage_1 = height // 2` | **high**: at this size the mouth spans only a few dozen pixels (S1 measures it); fine lip shape can only be invented by the upsampler |
| stage 2 | x2 latent spatial upsampler + distilled LoRA, **3 denoising steps** (sigmas 0.909 -> 0) | same | **high** (smoothing / detail) |
| steps (stage 1) | 30 | 30 | medium |
| video CFG / STG / rescale | 3.0 / 1.0 (block 28) / 0.7 | same | medium (guidance and rescale change contrast and motion size) |
| audio-video coupling (a2v / v2a modality scale) | 3.0 / 3.0 | same | medium (mouth follows the generated audio) |
| audio CFG | 7.0 | same | low |
| first-frame conditioning | frame 0, strength 1.0, re-compressed as H.264 **CRF 18** before encoding | CRF 18 (model default for >= 2.4); can be set per image (`--image path 0 1.0 <crf>`) | medium (slight blur of the conditioning frame) |
| seed | 1, then 2 if whisper fails | 10 | low (but gate noise never measured) |
| precision / offload | bf16, CPU offload | | low |

## 5. Decode and encode

| setting | ours | default | suspicion |
|---|---|---|---|
| VAE decode | bf16, auto tiling | same | low-medium |
| output mp4 | H.264 **CRF 19**, preset veryfast, 25 fps, 768x768 | same | medium (fine mouth texture lost before cropping) |

## 6. Label check (`a21/a21_check.py`)

whisper-large-v3 on the generated **audio**, normalised exact match, else seed 2, else dropped (yield 30/30 zero-shot).
It checks the audio, never the mouth: a clip with clear audio and a mumbled mouth passes. Selection bias, low for readability.

## 7. Mouth crop: devcrop, the phone front end (`.../ondevice_reference/devcrop.py` + `edgebench/frontends.py`, SERVER_RECIPE.json)

Same code for real and generated clips.

| setting | value | suspicion |
|---|---|---|
| frame sampling | PyAV decode, causal 25 Hz (sample k uses the first frame with pts >= k/25) | low (LTX is already 25 fps; real 30 fps is resampled) |
| landmark detection | MediaPipe FaceLandmarker on the frame **downscaled to long side 640** (INTER_AREA), 28 points | medium (real 1920 frames: 0.33x; LTX 768: 0.83x) |
| landmark smoothing | causal EMA alpha 0.8 | low-medium (smooths small mouth motion equally for real and gen) |
| alignment | LMEDS partial affine to a mean face, warp of the **full-resolution** frame to 256x256 with **INTER_LINEAR** (no anti-aliasing when shrinking) | **medium-high**: big real 1080p faces are shrunk with aliasing (looks "sharper"), the 768 LTX face less so. Part of the sharpness gap may be this, not the generator |
| mouth box | 96x96 around the mouth in the 256 frame, INTER_LINEAR | low |
| colour -> grey | RGB @ [0.2989, 0.587, 0.114] | low (same as USR) |
| missing face | grey 0.421*255 (zero after normalisation) | low |

## 8. Judge clip file (`a21/a21_post.py rows`, `t2m2/g4.py realref`)

grey96 float16 -> round to uint8 -> 3 equal channels -> H.264 **CRF 12**, yuv420p, 25 fps, 96x96 mp4. Same for real
and generated. Suspicion low (CRF 12 is near-lossless), but the S1 audit measures it.

## 9. USR 2.0 judge (`asr_aug/synvid/judge.py`, conf `code/usr2/conf/decode/default.yaml`)

| setting | value | suspicion |
|---|---|---|
| model | USR 2.0 **Huge**, `vsr_huge_hr.pth`, zero-shot (never trained on the patient) | **high for interpretation**: readability = "how LRS3-like the mouth looks". G0 (blurry, slow) reads *better* than real (0.142 vs 0.231), so lower is not always more patient-like |
| preprocessing | /255 -> **CenterCrop 88** -> Grayscale -> Normalize mean 0.421 std 0.165 (LRS3 statistics) | medium (a clip with lower contrast gets a smaller normalised range) |
| decoding | BatchBeamSearch beam 40, CTC weight 0.1, length penalty 0.0, maxlenratio 1.0, no language model | low-medium (no LM: unusual words cost more) |
| text normalisation | lowercase, hyphen -> space, drop chars outside a-z ' | low |

## 10. Scores (`t2m2/g4.py score`, `a21_post.py verdict`)

- readability = **mean of per-clip WER capped at 1** (not pooled); pooled WER also reported.
- bar 0.372 = real s3ov_train mean + 0.15: a heuristic, not validated.
- sharpness = median per-frame Laplacian variance (96x96 grey), generated / real.
- likeness: a small CNN (ApNet) regresses mouth opening per frame from the 96x96 crop -> range (p95-p5), speed
  (p95 |change| x 25), seconds per word (active span / words); band = real p10..p90.
- **no contrast or brightness measure exists yet** (S1 adds it).

## 11. LoRA fine-tuning (`a21/lora/a21_lora.yaml`, `a21_lora_cfg.py`, LTX-2 trainer)

| setting | ours (base run) | suspicion |
|---|---|---|
| what is trained | LoRA on the transformer only; text encoder (Gemma 4 12B) and VAEs frozen | n/a |
| target modules | to_q, to_k, to_v, to_out.0 of **every** attention block (video, audio and audio-video cross attention) | medium (audio branch learns from TTS audio) |
| rank / alpha / dropout | 32 / 32 / 0 | low (r128 tested, no help) |
| lr / schedule / steps / batch | 1e-4 linear / 2,000 / 1 | low (lr 2e-5 tested) |
| training resolution | **768x768 at full resolution**, 25-169 frames | **high**: at generation the LoRA runs in stage 1 at **384x384** and again in stage 2 (stacked with the distilled LoRA). Trained at one scale, used at another |
| first-frame condition probability | 0.5 (1.0 in vidonly) | medium |
| captions | the gate prompt with the transcript quoted, trigger `semg3person` | medium (text conditioning: same template every clip, so only the quoted sentence varies) |
| audio target | Higgs TTS of the transcript, retimed to the patient's word timings | **high** (vidonly was the best sweep variant) |
| training clips | 725 of 882 pool clips (TTS filters), mixed MacBook / iPhone, 768 square crops of the source | medium (S8) |

## 12. Downstream WER (not in this round)
Generated npz grey96 -> extra training rows -> recipe R (1,000 updates, 5 seeds) -> WiSE 0.75, beam 10, CTC 0.1 ->
in-home 193 clips.

## Knobs most worth testing (ranked; none tested yet)
1. **Stage-1 resolution / pipeline**: one-stage at 768, or two-stage with a 1536 output then crop, or the `hq` pipeline.
   Tests whether mouth detail and motion are lost at 384 px.
2. **Negative prompt without "exaggerated expressions", "awkward pauses", "incorrect timing", "speech_ending_short"**
   (keep the quality terms). Tests the articulation and stretching problems directly.
3. **Positive prompt without "calm"** and with explicit large mouth movement (already S5 variant 1).
4. **Auto-duration (DurationHead)** instead of our length rule, if the weights exist for 2.5.
5. **24 fps** (model default) then resample to 25.
6. **First-frame CRF 0** (lossless conditioning) and an iPhone first frame (S4b).
7. **Guidance**: CFG 3.0 vs lower / higher, rescale 0.7 vs 0.45, STG off: contrast and motion size.
8. **devcrop anti-aliasing** check: does INTER_LINEAR shrinking make real crops look sharper than generated ones
   (S1 measures it; a fix would change real and generated alike and needs a decision, since the phone pipeline uses it).
9. **Judge prior**: add a second, patient-aware reader (e.g. the trained v1.8 model) alongside zero-shot USR so
   "readable" does not just mean "LRS3-like".
