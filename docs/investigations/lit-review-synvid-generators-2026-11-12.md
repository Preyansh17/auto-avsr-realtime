# Literature review (delta): generators for semg3 synthetic lip video, overall-WER goal

*Compiled 2026-11-12 (second pass the same day). 11 new items on top of `lit-review-text-to-video-generators-2026-11-11.md`
(16 papers). Scoping update, not a systematic review: no PRISMA flow, one reviewer.*

**Sources searched (2026-11-12):** web search, 13 queries (arXiv-focused; one restricted to paperswithcode.com / huggingface.co,
one restricted to ieeexplore / isca-archive / openreview); Google Scholar, 2 queries from 2025 on, first result page each;
Semantic Scholar API for citation counts (rate-limited, 6 of 9 lookups answered) and for the 41 papers citing SynthVSR,
all screened by title, 3 read; GitHub `Lightricks/LTX-2` trainer docs read directly; AudioVSR full text read from the ACL PDF. Papers with Code now
serves its listings through Hugging Face paper pages; that query returned only papers already known.
Marks: (page) = extracted from the fetched page by a sub-agent, not re-read by hand; (sec.) = secondary source only.

Scope: only what is new since 2026-11-11 or changes the ranking in `PLAN.md` 5.5. The question changed from "new words" to
"lower in-home WER overall".

## Summary

Three things changed. (1) **LTX-2.5 exists** (open weights, 2026-08) with an **audio-to-video pipeline and an audio-to-video
LoRA training mode**, so the label can come from a checked TTS track instead of prompt dialogue; this removes the 0.23-0.30
audio-WER label noise of prompt-driven models. (2) Two more open, trainable audio-driven video models exist on Wan 2.2
(TalkVerse-5B, Wan-S2V-14B). (3) Still **no paper reports a lip-reading WER for any 2025-2026 foundation or avatar model**,
and no paper tests mixing small sets from several generators as VSR training data. Every candidate needs our own readability
gate first. The one paper with a mixing-ratio study (AudioVSR) finds the best synthetic share near 50 % and small gains
(28.6 -> 26.0) on a weak baseline; nothing found raises the prior for a strong single-speaker model.

## Theme 1: Joint audio+video foundation models

### LTX-2.5 (Lightricks; HF `Lightricks/LTX-2.5`, GitHub `Lightricks/LTX-2`; no paper found)

- **What:** 22B video+audio diffusion transformer, successor of LTX-2.3. Checkpoints: dev bf16 (trainable), distilled (8 steps),
  int8 / NVFP4 quants; quick-start set about 66 GiB (page). Release 2026-08-11 (sec.).
- **Inference modes (page):** text-to-video, image-to-video (first frame), **audio-to-video** (`A2VidPipelineTwoStage`, source
  audio plus optional images), IC-LoRA video-to-video, keyframes. Default 24 fps; frames % 8 == 1; sides divisible by 32.
- **Training (trainer docs, read directly):** LoRA, full fine-tune, IC-LoRA. Listed modes include T2V, I2V (`first_frame`
  condition), V2V IC-LoRA (video-only by default), **A2V (video generated, audio frozen)** and AV2AV IC-LoRA. The shipped
  `a2v_lora.yaml`: rank 32, alpha 32, lr 1e-4, 2,000 steps, batch 1, bucket 768x512x49, validation 576x576x89 at
  **25 fps**. Audio is taken from the video unless `data.skip_audio: true`; an explicit `audio` column accepts a standalone
  `.wav`, so a separate audio track can be paired with a video. Every clip needs a caption. **80 GB+ VRAM** for the standard
  config; a 32 GB config uses INT8. LTX-2.5 needs its own fine-tuned Gemma 4 text encoder. Custom losses are supported through
  a `TrainingStrategy` subclass (`docs/custom-training-strategies.md`). No minimum dataset size is stated.
- **Licence (page):** gated, "LTX-2.x Community License"; free under $10M revenue; "transfer of fine-tunes may require a paid
  license". Academic use not stated explicitly.
- **Lips:** no lip-sync or speech number anywhere. New diffusion video decoder vs 2.3 (relevant to our sharpness fail, untested).
- **Relevance:** top candidate. Patient first frame + the Higgs driving audio we already have (2,261 files in `drive/final`).

### ID-LoRA (Dahan et al., arXiv 2603.10256; ECCV 2026 per Semantic Scholar; 8 citations)

- In-Context LoRA on LTX-2: face + voice from a first frame + short reference audio. ~3K pairs, one H100, 6,000 steps, rank 128.
  LSE-C 3.09-4.43, audio WER 0.054-0.113 (Whisper). Code "will be released" (page). Shows LTX LoRA personalisation is cheap.
  It needs a reference voice, which semg3 lacks.

## Theme 2: Audio-driven video diffusion on Wan 2.2

### TalkVerse (Wang et al., arXiv 2512.14938; CVPR 2026 Findings per Semantic Scholar)

- 2.3M clips / 6.3k h dataset, **5B checkpoints, training recipes and inference code released** (page). Sync-C on EMTD:
  TalkVerse-5B 5.47, Wan-S2V-14B 6.41, Hunyuan-Avatar 4.71, EMO2 4.58, EchoMimicV2 4.44. Licence not stated.
- **Relevance:** second generator family with open training code. Same failure class as LatentSync / KeySync (sync score, no
  readability evidence); needs the gate.

### Wan-S2V-14B, HunyuanVideo-Avatar (2505.20156), OmniAvatar (2506.18866), InfiniteTalk (2508.14033)

- Open audio-driven avatar models; none reports a reader WER. Wan-S2V has the best Sync-C of the open set on the one shared
  table, so the others wait behind it.

## Theme 3: Video-driven reenactment (no audio needed)

- **PortraitDirector** (Ji et al., arXiv 2604.19129, CVPR 2026): mouth motion from a driving video; no lip metric; code not
  stated. **IMTalker** (2511.22167), **Stable Video-Driven Portraits** (2509.17476): code promised / not stated.
  **LivePortrait** (2024) remains the open baseline.
- **Relevance:** allows "self-reenactment": the patient's own real mouth motion re-rendered under a new pose / scale / frame.
  Labels stay exact and articulation stays the patient's. Untested anywhere for VSR.

## Theme 4: Synthetic data for VSR / patient speech

### AudioVSR (Yang et al., EMNLP 2024, pp. 15352-15361; full text read)

- **Method:** Wav2Lip video generated from the real audio of the training clips, mixed with the real video ("data inflation").
- **Same-domain (LRS3, 433 h):** real 28.6, synthetic only 32.1, **real + 433 h synthetic 26.0**.
- **Cross-domain (train LRS3, test LRS2):** 30 h real 43.3 -> 40.8 with 29 h synthetic made from LRS2 audio; 433 h real
  38.9 -> 37.6 with 224 h synthetic; synthetic only 108-109.
- **Mixing ratio:** shares of 10 / 30 / 50 / 70 % tested; about 50 % (1:1) is best and the only share that improved in all
  four random draws. Wav2Lip and Wav2Lip-GAN give the same result (40.8 vs 41.4).
- **Relevance:** the only mixing-ratio study. Two cautions: the baselines are weak (26-43 % WER vs our ~10 %), and the gain
  came from re-rendering clips the model already had, not from new text. It suggests small doses are less stable than 1:1,
  which our frozen cap (synthetic at most 50 % of real) does not allow.

### SoniGAN (Liu, Zhang, Guimbretière, Zhang, arXiv 2610.15671; found by citation chaining; page)

- **Method:** text -> voice-cloned F5-TTS audio -> soft speech units -> two-stage GAN -> synthetic ultrasonic echo profiles for
  silent speech recognition. 76,382 sentences, 104 h synthetic vs about 21 h real (about 5:1).
- **Result (silent test set, overall WER):** 25.9 -> **23.6** with synthetic **pre-training**, then real fine-tuning (full
  system 14.9 with LM, Qwen rescoring and a 5-model ensemble). Unseen-word breakdown not stated. Code not stated.
- **Relevance:** the closest published analogue to our case (text-driven synthetic sensor data for silent speech, overall WER
  gain). Two differences from A20: synthetic data is used for pre-training, not mixed into the final fine-tune, and the
  dose is 5:1, not 0.5:1. Its model is small and trained from scratch; ours starts from a large pretrained lip reader.

### Others

- **Personalized Korean Lipreading** (Park et al., arXiv 2609.28988; page): no synthesis. LoRA-32 on 7 / 29 min of one
  user's video gains 2.13 / 3.58 CER points. Confirms that real minutes of the target speaker keep paying.
- **Su, Li, Liu** (FG 2025, "Lip Enhancement and Multi-View Simulation for Robust VSR in MAVSR 2025", closed access, metadata
  only): generates lip video from other viewpoints by pose estimation and 3D reconstruction as augmentation. Results not read.

- **Sato, Zhang, Saitoh** (IVCNZ 2025, "Sentence-Level Lip-Reading with Integrated Synthetic Data and Speaker Normalization"):
  already in PLAN 4.2; Scholar shows 0 citations.
- **LipGen** (2501.04204, ICASSP 2025): 15 citations (Semantic Scholar), 24 (Scholar). **SynthVSR** (CVPR 2023): 41 (Semantic
  Scholar). **Text2Lip**: 4.
- **Catalan zero-AV-resource** (2603.08249): in PLAN 4.2; synthetic mouths show less frame-to-frame change than real ones,
  the same defect as our generator's low speed.
- **Dysarthric TTS augmentation** (Soleymanpour 2201.11571, Leung 2406.08568, Hermann Interspeech 2023): single-generator
  audio augmentation helps weak baselines; no multi-generator study found. Our own Higgs audio results were null.
- Google Scholar, 2025 on: no paper on speaker-specific or patient synthetic video for lip reading; the hits were talking-face
  generation papers, two surveys and a thesis.

## Gaps

- No reader WER for LTX-2.5, Wan-S2V, TalkVerse or any reenactment model.
- No study of mixing several generators' clips for VSR; no single-speaker, strong-baseline, patient case.
- Synthetic pre-training followed by real fine-tuning is untested for lip video (SoniGAN did it for ultrasound).
- No LTX A2V LoRA trained on audio that is not the speaker's own voice (our case: aligned TTS or weak patient audio).
- Local bounds unchanged: real video of a new word is worth 4-5 of 81 in-home errors; 285 generated generic clips gave
  +29 [-16, 74] (A20).

## Papers without code: can we write our own?

Yes where the method is small and trains on our 46 minutes. No where the paper's value is weights trained on thousands of
hours. Effort figures are estimates.

| paper | missing | write it ourselves? |
|---|---|---|
| Text2Lip (text -> visemes -> landmarks -> renderer) | code | **Yes.** Stage 1: text -> lip-landmark trajectory, trained on the FAN landmarks already saved for the 912 pool clips. Stage 2: landmark -> 96x96 mouth crop renderer with SSIM + adversarial loss (ParaLip's fix for blur). Targets both G4 fails (sharpness, motion speed). ~3-4 days of code, 10-15 GPU-h. Same family as our current generator. |
| STARCaster / MoCoTalk (lip-reader loss inside video diffusion) | code | **Yes, as an add-on to an LTX-2.5 LoRA.** Custom `TrainingStrategy`: decode a few frames, crop the mouth, match frozen Auto-AVSR features. ~2-3 days; memory-heavy (22B model + VAE decode). The one loss with published support (TalkLip). |
| ID-LoRA | code, weights | **Not needed.** The trainer already has IC-LoRA and AV2AV; identity comes from the first frame plus a pool LoRA. |
| PortraitDirector, IMTalker, Stable Video-Driven Portraits | weights | **No.** The value is the pretrained model; LivePortrait covers the function. |
| OmniTalker | weights | **No.** Same reason. |

## Ranking (carried into PLAN.md section 6)

Order set 2026-11-12 at Preyansh's request: text-driven generators first, audio-driven ones kept and run after them.

| rank | candidate | why here |
|---|---|---|
| 1 | LTX-2.5 zero-shot, text-to-video: patient first frame + sentence quoted in the prompt | open, trainable, cheap kill test; label checked by whisper on the generated audio |
| 2 | Small-set screen incl. our own generator, plus a synthetic-pre-training arm (SoniGAN recipe) | cheapest training tests; build the harness every other arm needs |
| 3 | MOVA-720p zero-shot (Apache-2.0, image+text -> video+audio, LoRA scripts); Ovi as a third small set | second open text-driven family; low prior |
| 4 | Self-reenactment capture augmentation (LivePortrait) | real articulation + exact labels; needs the capture diagnostic first |
| 5 | LTX-2.5 text-to-video (I2V) LoRA on the 46-min pool, lip-reader loss as add-on | tens of GPU-h; only after rank 1 shows signal |
| 6 | Two-stage text -> landmark -> crop generator (own Text2Lip) | only if generator quality looks like the constraint |
| 7 | Audio-driven, after the text-driven gates: LTX-2.5 audio-to-video mode (same env, checked TTS label), then Wan-S2V-14B / TalkVerse-5B | kept at lower priority; same class as the failed LatentSync / KeySync routes |
| skip | HunyuanVideo-Avatar, OmniAvatar (behind Wan-S2V); MiniMax H3 (weights reported to exclude the US, sec.); Kandinsky 6.0 (unverified, sec.); closed APIs (patient video leaves the cluster) | |

## Reading order

1. `ltx-trainer` docs: `training-modes.md` (A2V), `dataset-preparation.md`, `custom-training-strategies.md`.
2. SoniGAN (pre-train on synthetic, fine-tune on real) and AudioVSR (mixing ratio).
3. TalkVerse (open Wan 2.2 audio-driven recipe).

## BibTeX

```bibtex
@inproceedings{dahan2026idlora, title={ID-LoRA: Identity-Driven Audio-Video Personalization with In-Context LoRA}, author={Dahan, Aviad and Yanuka, Moran and Kraicer, Noa and Wolf, Lior and Giryes, Raja}, booktitle={ECCV}, year={2026}, note={arXiv:2603.10256}}
@inproceedings{wang2026talkverse, title={TalkVerse: Democratizing Minute-Long Audio-Driven Video Generation}, author={Wang, Zhenzhi and Wang, Jian and Ma, Ke and Lin, Dahua and Zhou, Bing}, booktitle={CVPR Findings}, year={2026}, note={arXiv:2512.14938}}
@inproceedings{ji2026portraitdirector, title={PortraitDirector: A Hierarchical Disentanglement Framework for Controllable and Real-time Facial Reenactment}, author={Ji, Chaonan and Qi, Jinwei and Xu, Sheng and Zhang, Peng and Zhang, Bang}, booktitle={CVPR}, year={2026}, note={arXiv:2604.19129}}
@inproceedings{yang2024audiovsr, title={AudioVSR: Enhancing Video Speech Recognition with Audio Data}, author={Yang, Xiaoda and Cheng, Xize and Duan, Jiaqi and Qiu, Hongshun and Hong, Minjie and Fang, Minghui and Ji, Shengpeng and Zuo, Jialong and Hong, Zhiqing and Zhang, Zhimeng and Jin, Tao}, booktitle={EMNLP}, pages={15352--15361}, year={2024}}
@article{liu2026sonigan, title={Synthesizing Ultrasonic Echo Profiles from Text for Open-Vocabulary Silent Speech Recognition}, author={Liu, Jiacheng and Zhang, Ruidong and Guimbreti{\`e}re, Fran{\c{c}}ois and Zhang, Cheng}, journal={arXiv preprint arXiv:2610.15671}, year={2026}}
@article{park2026korean, title={Personalized Korean Lipreading as Visual Speech Recognition: Transfer, Census and Adaptation on OLKAVS}, author={Park, Se Un and Kim, Hakjun and Roh, Taehoon and Park, Junyoung}, journal={arXiv preprint arXiv:2609.28988}, year={2026}}
@inproceedings{su2025lipenhancement, title={Lip Enhancement and Multi-View Simulation for Robust Visual Speech Recognition in MAVSR 2025}, author={Su, Fei and Li, Cancan and Liu, Juan}, booktitle={IEEE FG}, year={2025}, doi={10.1109/FG61629.2025.11099112}}
@inproceedings{sato2025sentence, title={Sentence-Level Lip-Reading with Integrated Synthetic Data and Speaker Normalization}, author={Sato, M. and Zhang, H. and Saitoh, T.}, booktitle={IVCNZ}, year={2025}}
@misc{lightricks2026ltx25, title={LTX-2.5}, author={{Lightricks}}, year={2026}, howpublished={\url{https://huggingface.co/Lightricks/LTX-2.5}}}
```
