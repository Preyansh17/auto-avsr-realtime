# Literature review: text-to-video generators for semg3 synthetic lip-reading data
*Compiled 2026-11-11 · 16 papers · Sources: arXiv, GitHub project pages, web search (Semantic Scholar / Papers with Code not
queried separately; the search budget ran out before the last query, see "Not done")*

Scope: generators that turn **text** into mouth / face video of one speaker without that speaker's audio, usable as training
video for the semg3 lip reader. Screened against the closed items in `PLAN.md` 3.3, 4 and 5 and `asr_aug/synvid/README.md`
(A10-A20). Numbers marked (summary) came from a model-extracted summary of a truncated page and are unverified.

## Summary
No published text-to-video generator is a drop-in for this task. Three families exist. (1) Small text-to-lip models
(ParaLip, Text2Lip) are the same design as our A13-A16 generator; only ParaLip has code. (2) Large joint audio+video models
(LTX-2, MOVA, Ovi; closed: Veo 3.1, Kling 2.6, Sora 2, Wan 2.6, Seedance 1.5) speak a sentence written in the prompt and
two of them ship LoRA training code. (3) Audio-driven talking-head diffusion with a lip-reading loss (STARCaster, MoCoTalk)
has no code and still needs audio. **No paper in families 2-3 reports a lip-reading WER on the generated video**; three 2026
benchmarks score lips only with SyncNet-style sync, the metric that did not predict readability in our LatentSync / KeySync
runs (0.84-1.00 judge error). The one candidate with a concrete path is LTX-2 (open weights, open trainer, already fine-tuned
for talking heads by two groups), behind a cheap zero-shot readability gate.

## Theme 1: Text-to-lip models (same family as our generator)

### Parallel and High-Fidelity Text-to-Lip Generation — ParaLip (Liu et al., arXiv 2107.06831; AAAI 2022 per the repo README)
- **TL;DR:** Non-autoregressive text -> lip frames with a duration predictor; names blur as the main defect and adds SSIM + adversarial losses.
- **Results (GRID, GT durations):** base PSNR 30.24 / SSIM 0.896 / LMD 0.998 / FID 56.36; +SSIM+ADV 28.36 / 0.873 / 1.077 / 39.74. Sharper (FID) but landmarks slightly worse. No lip-reading metric.
- **Code:** https://github.com/Dianezzy/ParaLip (checkpoint; inference documented, no licence shown).
- **Relevance:** our G4 fail was sharpness 0.50-0.52 (bar 0.7) and slow motion; this is the published fix for exactly that, with a stated accuracy cost.

### Text2Lip (Wang et al., arXiv 2508.02362, 2025)
- **TL;DR:** text -> visemes -> landmarks -> EchoMimic-based renderer.
- **Results (GRID, reader WER):** 39.43 vs ground truth 39.48; TTS-audio-driven 44.29. Sync-C 4.64 (Sonic 5.85).
- **Code:** none found (project page lists paper only).
- **Relevance:** only text-driven paper with a reader WER; GRID-scale, not reproducible.

### OmniTalker (Wang et al., arXiv 2504.02433, 2025)
- **TL;DR:** text + one reference clip -> speech and 512x512 video (blendshape codes + warp GAN). Sync-C 6.37 (Hallo 6.53). No lip-reading metric.
- **Code:** not stated.

### Face2VoiceSync (Kang et al., arXiv 2507.19225, 2025) / VisualSpeaker (Symeonidis-Herzig et al., arXiv 2507.06060, 2025)
- Both go text -> TTS audio -> audio-driven renderer (Hallo; FLAME + Gaussian avatar). VisualSpeaker's AutoAVSR lip-reading loss cuts lip vertex error 3.85 -> 1.69 mm on MEAD. No reader WER; no code stated.
- **Relevance:** audio-driven route, closed here (A10-A12).

## Theme 2: Joint audio+video foundation models (text in the prompt is spoken)

### LTX-2 (HaCohen et al., arXiv 2601.03233, 2026)
- **TL;DR:** 14B video + 5B audio streams, text / image+text -> video with speech from quoted dialogue.
- **Code:** https://github.com/Lightricks/LTX-2 — weights + `ltx-trainer` (LoRA, full fine-tune, IC-LoRA). Code Apache-2.0; weights under a gated "LTX-2 Community License". ~66 GiB download.
- **Results:** no sync or lip-reading number in the paper. Benchmarks below.
- **Relevance:** the only open model with training code *and* evidence of talking-head fine-tuning (EditYourself on LTX-Video; the OmniHuman "LTX-ft" row).

### MOVA (SII-OpenMOSS, arXiv 2602.08794, 2026)
- **TL;DR:** 32B (18B active) image+text -> video+audio; LoRA scripts (about 18 GB / GPU low-resource mode); inference 12-48 GB.
- **Code:** https://github.com/OpenMOSS/MOVA (Apache-2.0 repo). LSE-C 7.45 on Verse-Bench.

### Ovi (Low et al., arXiv 2510.01284, 2025)
- **TL;DR:** text / image+text -> 5-10 s video+speech, 24-80 GB. **Training code not released.**
- **Code:** https://github.com/character-ai/Ovi (inference only).

### Benchmarks: AVGen-Bench (Zhou et al., arXiv 2604.08540), OmniHuman (Zhu et al., arXiv 2604.18326), T2AV-Compass (Cao et al., arXiv 2512.21094)
- **None reads the lips.** Lip = SyncNet / LatentSync score; speech = ASR on the generated audio.
- AVGen-Bench, lip offset (frames, lower better) / speech score: LTX-2.3 2.00 / 86.7; Kling 2.6 2.30 / 89.6; Veo 3.1 Fast 2.39 / 94.5; Sora 2 4.50 / 88.6; LTX-2 4.76 / 87.1; Ovi 5.40 / 76.5. Stated failures: wrong or dropped words, mismatched lips.
- OmniHuman, sync (higher better) / audio WER: Veo3 8.32 / 0.24; Kling 2.6 7.91 / 0.23; LTX fine-tuned 7.11 / 0.27; Ovi 6.97 / 0.29; LTX-2 6.91 / 0.29; MOVA 6.18 / 0.26.
- **Relevance:** audio WER 0.23-0.30 means about a quarter of the words are not the prompt's words, i.e. label noise before any lip question.

## Theme 3: Lip-reading losses inside video diffusion (audio-driven)

### STARCaster (Paraperas Papantoniou et al., arXiv 2512.13247) / MoCoTalk (Ye et al., arXiv 2605.08050)
- Decode the latent, crop the mouth, compare frozen lip-reader features (MoCoTalk: 2 frames per step). Effect is small on sync: STARCaster LSE-C 5.14 -> 5.49 (summary); MoCoTalk Sync-C 1.171 -> 1.191 (FVD 93.1 -> 40.8).
- No reader WER, no code, audio-driven, trained on 34k videos / 11M frames.

### Lip Forcing (Cho et al., arXiv 2606.11180) / EditYourself (Flynn et al., arXiv 2601.22127) / FLOAT (Ki et al., ICCV 2025, arXiv 2412.01064)
- Audio-driven; SyncNet reward or plain flow matching; no lip-reading metric. EditYourself: LTX-Video base, 475 h, 8 x H100 x 42 h (summary). FLOAT: flow matching over motion latents, the published way to avoid over-smoothed motion.

## Gaps and open problems
- No lip-reading WER for any 2025-2026 foundation or avatar model. Readability of LTX-2 / MOVA / Veo mouths is unknown.
- No text-to-video model has been personalised to one speaker from under an hour and then tested as VSR training data.
- Joint models need an audio track to train on; semg3's is weak. Fine-tuning would use video + weak or TTS audio, untested anywhere.
- Latent video VAEs lose lip detail (LatentSync's own caveat; our sharpness 0.64 for every diffusion arm). Applies to all of theme 2.
- Local bound, independent of generator: real video of a new word gives -5 to -7 errors on the held-out split, about 4-5 of 81 in-home errors (`a18/results.md`). A perfect generator cannot exceed it.

## Candidates, screened against closed items
| candidate | status | why |
|---|---|---|
| **LTX-2.3 zero-shot gate** (patient frame + sentence in prompt, ~30 clips, existing `judge.py`, G4 thresholds) | only new thing worth a try; 2-3 GPU-h | open, best open lip score, cheap kill test; stop if readability > 0.6 |
| LTX-2 LoRA on the 46-min pool | only if the gate is under 0.372 | tens of GPU-h; audio stream problem; ceiling 4-5 errors |
| G4b: our generator + SSIM / adversarial (ParaLip) or flow-matching head (FLOAT) | optional, 8-12 GPU-h | fixes the G4 sharpness / motion fail; but blurry clips already give ~2/3 of the real-video gain, so at most ~1-2 more errors |
| MOVA LoRA | behind LTX-2 | lower sync than LTX-2, heavier |
| Ovi | skip | no training code, worst lip scores |
| Veo 3.1 / Kling 2.6 / Seedance (closed) | skip unless IRB allows | patient face video would leave the cluster; no fine-tuning |
| Text2Lip, OmniTalker | skip | no code |
| STARCaster, MoCoTalk, Lip Forcing, EditYourself, Face2VoiceSync, VisualSpeaker | skip | audio-driven (closed A10-A12), no code, no readability evidence |

Order: wait for A20 (generic-text clips from the current generator, in flight). If A20 shows no change, more or better
generated video is not the constraint and none of the above should run. If A20 shows a gain, run the LTX-2.3 gate, then G4b.

## Not done
- Last search (single-speaker LoRA of video diffusion for lip articulation) failed on a usage limit. Semantic Scholar and Papers with Code were not queried directly; citation counts not collected.
- T2AV-Compass table and STARCaster / Lip Forcing / EditYourself details are partly (summary).

## Reading order suggestion
1. ParaLip — same design as our generator, names the blur trade-off.
2. AVGen-Bench — what current text-to-audio-video models get wrong on speech.
3. LTX-2 + its trainer README — feasibility of the gate and LoRA.
4. Text2Lip — the only text-driven reader WER.

## BibTeX
```bibtex
@article{liu2021parallel, title={Parallel and High-Fidelity Text-to-Lip Generation}, author={Liu, Jinglin and Zhu, Zhiying and Ren, Yi and Huang, Wencan and Huai, Baoxing and Yuan, Nicholas and Zhao, Zhou}, journal={arXiv preprint arXiv:2107.06831}, year={2021}}
@article{wang2025text2lip, title={Text2Lip: Progressive Lip-Synced Talking Face Generation from Text via Viseme-Guided Rendering}, author={Wang, Xu and Tang, Shengeng and Wang, Fei and others}, journal={arXiv preprint arXiv:2508.02362}, year={2025}}
@article{wang2025omnitalker, title={OmniTalker: One-shot Real-time Text-Driven Talking Audio-Video Generation With Multimodal Style Mimicking}, author={Wang, Zhongjian and Zhang, Peng and Qi, Jinwei and others}, journal={arXiv preprint arXiv:2504.02433}, year={2025}}
@article{kang2025face2voicesync, title={Face2VoiceSync: Lightweight Face-Voice Consistency for Text-Driven Talking Face Generation}, author={Kang, Fang and Cao, Yin and Chen, Haoyu}, journal={arXiv preprint arXiv:2507.19225}, year={2025}}
@article{symeonidis2025visualspeaker, title={VisualSpeaker: Visually-Guided 3D Avatar Lip Synthesis}, author={Symeonidis-Herzig, Alexandre and Sincan, {\"O}zge Mercano{\u{g}}lu and Bowden, Richard}, journal={arXiv preprint arXiv:2507.06060}, year={2025}}
@article{hacohen2026ltx2, title={LTX-2: Efficient Joint Audio-Visual Foundation Model}, author={HaCohen, Yoav and Brazowski, Benny and Chiprut, Nisan and others}, journal={arXiv preprint arXiv:2601.03233}, year={2026}}
@article{openmoss2026mova, title={MOVA: Towards Scalable and Synchronized Video-Audio Generation}, author={{SII-OpenMOSS Team} and Yu, Donghua and Chen, Mingshu and Chen, Qi and others}, journal={arXiv preprint arXiv:2602.08794}, year={2026}}
@article{low2025ovi, title={Ovi: Twin Backbone Cross-Modal Fusion for Audio-Video Generation}, author={Low, Chetwin and Wang, Weimin and Katyal, Calder}, journal={arXiv preprint arXiv:2510.01284}, year={2025}}
@article{zhou2026avgenbench, title={AVGen-Bench: A Task-Driven Benchmark for Multi-Granular Evaluation of Text-to-Audio-Video Generation}, author={Zhou, Ziwei and Lai, Zeyuan and Wang, Rui and others}, journal={arXiv preprint arXiv:2604.08540}, year={2026}}
@article{zhu2026omnihuman, title={OmniHuman: A Large-scale Dataset and Benchmark for Human-Centric Video Generation}, author={Zhu, Lei and Cai, Xing and Chen, Yingjie and others}, journal={arXiv preprint arXiv:2604.18326}, year={2026}}
@article{cao2025t2avcompass, title={T2AV-Compass: Towards Unified Evaluation for Text-to-Audio-Video Generation}, author={Cao, Zhe and Wang, Tao and Wang, Jiaming and others}, journal={arXiv preprint arXiv:2512.21094}, year={2025}}
@article{paraperas2025starcaster, title={STARCaster: Spatio-Temporal AutoRegressive Video Diffusion for Identity- and View-Aware Talking Portraits}, author={Paraperas Papantoniou, Foivos and Galanakis, Stathis and Potamias, Rolandos Alexandros and others}, journal={arXiv preprint arXiv:2512.13247}, year={2025}}
@article{ye2026mocotalk, title={MoCoTalk: Multi-Conditional Diffusion with Adaptive Router for Controllable Talking Head Generation}, author={Ye, Xinyan and Deng, Jiankang and Edalat, Abbas}, journal={arXiv preprint arXiv:2605.08050}, year={2026}}
@article{cho2026lipforcing, title={Lip Forcing: Few-Step Autoregressive Diffusion for Real-time Lip Synchronization}, author={Cho, Paul Hyunbin and Jang, Jinhyuk and Lee, SeokYoung and others}, journal={arXiv preprint arXiv:2606.11180}, year={2026}}
@article{flynn2026edityourself, title={EditYourself: Audio-Driven Generation and Manipulation of Talking Head Videos with Diffusion Transformers}, author={Flynn, John and Paier, Wolfgang and Dinev, Dimitar and others}, journal={arXiv preprint arXiv:2601.22127}, year={2026}}
@inproceedings{ki2025float, title={FLOAT: Generative Motion Latent Flow Matching for Audio-driven Talking Portrait}, author={Ki, Taekyung and Min, Dongchan and Chae, Gyeongsu}, booktitle={ICCV}, year={2025}}
```
