# Literature review: when synthetic video helps a downstream model (2026-11-28)

Scope: three sweeps (strong-baseline, filtering, metrics/uses) read through web search plus HTML pages (arXiv, ACL). One reviewer pipeline, not systematic. Queries covered: synthetic gain vs real-data scale (video, ASR, driving, images); personalized/dysarthric ASR with synthetic data; lip-reading-expert losses for talking heads; TTS data selection and ASR-WER filtering; reward/preference tuning of talking-head diffusion; gradient/utility selection of synthetic data; FID/FVD vs downstream utility; synthetic-pretrain-then-real-finetune vs mixing; synthetic video for AVSR/VSR. Verification re-opened 15 sources. "text" means the number was confirmed in the paper HTML. "abstract" means only the abstract or a search summary was seen. Unverified items are not used as evidence below. A caveat: we found no paper that trains a video-only lip reader on generated video, so every lesson here is by analogy.

## Summary

- Synthetic gain shrinks as the real baseline gets stronger. Driving planner: L2 error fell 1.39 to 1.18 m with 8k real clips but only 1.09 to 1.04 m with 28k real. The authors call the effect "relatively marginal" for large real sets (2503.18108, text).
- A strong dysarthric baseline gains little. Whisper-large-v3 personalized to 8.05 WER reached 7.47 with 100% synthetic added, about 7% relative. Stroke got worse (9.04 to 9.18) (2505.12991, text).
- On TORGO, hybrid real+synthetic did not beat real-only (25.12 vs 24.44 WER). Gains were limited to moderate-severe speakers (2606.19823, abstract page, numbers read).
- Generated-video pretraining for action recognition helped few-shot but flipped negative on UCF-101 at K=16 (94.3 to 94.0). HMDB-51 kept gaining (+2.6) (2505.19495, text).
- The synthetic-real gap persists even with huge volume. Best TTS-trained ASR still has WER ratio 1.46 vs real, and an extrapolated at least 1M hours would be needed to match (2410.12279, text). This parallels our +0.09 gap.
- "Keep only what the recognizer reads correctly" is risky. In TTS selection, low-confidence 30% gave 3.05/8.28 WER versus high-confidence 3.24/8.65 (baseline 3.5/8.7). Real-vs-synthetic-classifier selection gave 2.97/8.09 (2306.00998, text).
- Generator-side lip-reader feedback works for readability: generated LRS2 clips read at 103.57 WER without the lip loss, 23.43 with it, real 23.82 (TalkLip, text). It was not tested as training data for a recognizer.
- Fidelity metrics poorly predict utility: FID correlation with ImageNet classifier accuracy 0.16 (1905.10887, text).

## 1. Strong baselines and the synthetic-real gap

- Ge et al., 2025, arXiv 2503.18108 (text, verified): Gaussian-splat synthetic samples for end-to-end driving. Table: L2 1.39 to 1.18 and collision rate 0.52 to 0.45 on 8k real; L2 1.09 to 1.04 and collision rate 0.32 to 0.25 on 28k real.
- Li et al., 2025, arXiv 2505.19495 (text, verified): CogVideoX-2B clips pretraining TC-CLIP. HMDB-51 top-1 K=2/4/8/16: 58.6 to 63.0, 63.3 to 65.6, 65.5 to 68.9, 68.8 to 71.4. UCF-101: 86.8 to 88.1, 90.1 to 91.3, 92.0 to 92.9, 94.3 to 94.0. No variance reported. The earlier sweep's HMDB gains (+4.4, +2.3, +3.4, +2.6) are verified.
- Minixhofer et al., 2024, 2410.12279 (text, verified): TTS-only ASR. WER ratio 1.46 best (DDPM, 2,500 h, 1,531 speakers). At 100 h the ratio is 3.62-3.92 (MSE) vs 7.44-8.33 (DDPM).
- Wagner et al., 2025, 2505.12991 (text, verified): dev WER 8.05 to 7.71/7.57/7.47 at 10/50/100% synthetic. Per etiology baseline to 100%: ALS 6.54 to 4.91, CP 18.68 to 16.47, Down 22.95 to 22.10, PD 7.01 to 6.50, stroke 9.04 to 9.18. Baseline = their personalized AdaLoRA run (#10), not a stock model; models were picked on a dev subset and the synthetic runs were not scored on test1 (Sec. 4, 4.5), so the dev gains are optimistic (re-checked 2026-11-28).
- Singh et al., Interspeech 2026, 2606.19823 (abstract page, numbers read): Whisper-medium on TORGO. Zero-shot 31.62, real FT 24.44, hybrid 25.12, clone-only 26.00.
- Ngo et al., 2025, 2508.06391 (text, verified): one stroke speaker, only 21 min real data. FastConformer WER 21.9 to 18.3 (real vs real+synthetic), Whisper-turbo 35.0 to 30.4. Synthetic helps when real data is tiny and the voice is dysarthric-styled. That is the opposite regime from our 0.078-WER reader.
- Buitrago and Hernando, 2026, 2603.08249 (text, verified): AV-HuBERT Large trained on ~723 h synthetic Catalan talking heads with real audio. AV 19.6 vs audio-only 23.1 WER, but video-only 105 WER. Synthetic video helps only through the audio path. The sweep's Spanish LIP-RTVE/CMU-MOSEAS numbers were NOT found in the paper and are dropped.
- Unverified, not relied on: Labrak et al. 2606.29031 (RIR degradation of synthetic speech), Halychanskyi et al. 2604.27273 (fixed synthetic budget dilutes real data), Yu et al. 2312.02253 (diverse non-fine-tuned images help), SimScale 2511.23369 (gain +2.3 falls to +0.6 with a stronger backbone). All are plausible, from abstracts or sweep text only.

## 2. Filtering and task-feedback generation

- TalkLip (CVPR 2023, 2303.17480, text, corrected): Table 1 gives LRS2 WER of generated clips (AV-HuBERT large / Conformer): ground truth 23.82/40.9; Wav2Lip 82.06/73.9; no lip loss 103.57/82.2; TalkLip (gg+cc) 23.43/35.1; TalkLip (ll) 45.74/55.7. The sweep's "25.31/36.5" was not found and is dropped.
- Liu et al., 2023, 2306.00998 (text, verified): 20-layer Emformer on LibriSpeech 960 h plus 4.11M TTS utterances. All TTS 2.97/8.05; random 30% 3.21/8.63; confidence-low 30% 3.05/8.28; confidence-high 30% 3.24/8.65; ULM-perplexity-low 3.01/8.20; Arcface classifier 2.97/8.09. The paper's own conclusion: the best subset is the *medium* band of a real-vs-synthetic classifier score (Xent 0.2-0.5, 2.96/8.16 with 27 % of the data), neither the most nor the least real-looking (all seven numbers re-checked against Table 1, 2026-11-28). Caveat: unfiltered TTS already helped there; in our runs it never did.
- Unverified, not relied on: SpeeChain 2301.02966 (claimed WER filtering hurt), FROST 2609.29988 and 2607.02637 (selection by gradient or fidelity-diversity), FantasyTalking2 2508.11255 (preference tuning of talking-head diffusion), VisualSpeaker 2507.06060 (lip-reader feature loss), HI-TransPA 2511.09915.

## 3. Utility metrics and non-mixing uses

- Ravuri and Vinyals, NeurIPS 2019, 1905.10887 (text, verified): real ResNet 73.09/91.47 top-1/top-5; BigGAN-deep 42.65/65.92; VQ-VAE-2 54.83/77.59. FID correlation 0.16; IS correlation -0.86 (authors call it misleading). Naive augmentation: only low-truncation BigGAN-deep added about +0.2 top-5 over 92.97; other synthetic data hurt.
- Minixhofer 2310.00706 (abstract): recognizer trained on synthetic and scored on real correlates with MOS. Supports judging generators by train-on-synthetic, test-on-real, not by a stock reader.
- Unverified: RoentGen-v2 2508.16783 (pretrain-then-finetune +6.5% vs naive mixing +2.7%, abstract), DigiFace-1M 2210.02579, OOV synthetic audio with EWC 2011.11564 (57% relative reduction on OOV utterances, abstract), Leung et al. 2406.08568 (TORGO Whisper-medium 56.14 to 20.45, text in sweep, not re-checked).

## What this means for semg3

The literature gives little reason to expect a gain from more of the same mixing. The setting is a strong in-distribution baseline (0.078 WER), a +0.09 gap on synthetic clips, and a fixed generator. Every analogue in that regime shows null or about 7% relative gain (2505.12991, 2606.19823, 2503.18108). Ranked options:

1. **Stop mixing; evaluate generator variants by train-on-synthetic, test-on-real (CAS style).** Evidence: FID and IS do not track utility (1905.10887, text); 2310.00706 (abstract) supports the recognizer-trained metric. Cost is low and it replaces the stock-reader gate, which found only that our best clips read as well as real clips with a stock reader. Prior: informative about the generator, it will not by itself raise real WER.
2. **Synthetic-first (pretrain or LoRA stage), then real-only fine-tune.** We only tried real-first. Evidence is thin and indirect: 2505.19495 (text) used synthetic pretraining, helping when real data was scarce but not at K=16 on UCF-101; the radiograph claim (+6.5% vs +2.7%) is abstract only. Prior of a real-WER gain: low (reviewer's subjective ~10-15 %, not from any source), since our real data is not scarce.
3. **Selection that keeps hard or real-distinguishable clips, not only the easiest.** Evidence: 2306.00998 (text, large Emformer system where unfiltered TTS already helped); keep-confident (easy) TTS did worse than keep-low-confidence, and a medium band of a real-vs-synthetic score was best. The analogue for us: drop clips J reads perfectly *and* clips J cannot read at all, keep the middle. Prior: low, because our unfiltered data was already neutral to harmful.
4. **Generator feedback (lip-reader reward or loss on the LTX LoRA).** Evidence: TalkLip made generated clips read at real level (23.43 vs 23.82 WER) but never trained a recognizer on them. It attacks the +0.09 gap directly, but a smaller gap only matters if the recognizer then gains, which this literature does not show. Prior: moderate for closing the readability gap, low for real-WER gain. Costly for a diffusion model.
5. **Harder test slices.** Driving and action papers report the largest synthetic gains on hard splits (SimScale navhard, from the sweep, unverified). *Already covered for us*: the D primary readout was the in-home set (different capture conditions from the MacBook/iPhone training clips, i.e. the hard split), and it was null; the read-speech test roles were also flat. Little left to gain from changing the test slice.
6. **Degrade or diversify synthetic clips toward real capture conditions.** Based on unverified 2606.29031 and our finding (c). Cheap to try, but weakly supported.

Honest bottom line: synthetic lip video has improved video-only readers only for weak, multi-speaker baselines (SynthVSR, AudioVSR: LRS3 28.6 -> 26.0 WER; already reviewed in PLAN 4.2 / 7.22.3). No source shows it improving a strong reader already fine-tuned on the target speaker, which is our case (0.078 WER on real clips under J). The only new synthetic-video AVSR result (2603.08249) gains through the audio path (video-only 105 WER). Expect null results while real data is not scarce and the generator stays +0.09 behind real.

## Verification log

Spot-checks added after the pipeline (2026-11-28, independent re-reads of the HTML): 2505.12991 Tables 1, 3, 4 - every number matches; 2306.00998 Table 1 - every number matches. Two statements in the pipeline's draft were corrected by hand: the bottom line (SynthVSR / AudioVSR do show video-only gains, on weak baselines) and option 5 (our in-home test already is the hard split).


| Claim | Source | Status |
|---|---|---|
| Driving L2/CR 8k vs 28k real | 2503.18108 | verified |
| TC-CLIP few-shot HMDB/UCF numbers | 2505.19495 | verified |
| TTS WER ratio 1.46, 100 h ratios, 1M h | 2410.12279 | verified |
| Dysarthric Whisper 8.05 to 7.47, per etiology | 2505.12991 | verified (ALS 100% = 4.91; 4.73 is 50%) |
| TORGO 31.62/24.44/25.12/26.00 | 2606.19823 | verified |
| One-speaker 21.9 to 18.3, 35.0 to 30.4 | 2508.06391 | verified (21 min real) |
| Catalan 19.6 vs 23.1, video-only 105 | 2603.08249 | verified |
| Spanish 9.3 to 8.1, 15.4 to 12.9 | 2603.08249 | not found, dropped |
| TalkLip 103.57 / 23.43 / GT 23.82 | 2303.17480 | verified |
| TalkLip "25.31/36.5" | 2303.17480 | not found, dropped |
| Selection table 3.5/8.7 ... 2.97/8.09 | 2306.00998 | verified |
| CAS 73.09, 42.65, 54.83, FID corr 0.16 | 1905.10887 | verified (IS -0.86 flagged misleading by authors) |
| SimScale, Labrak, Halychanskyi, Yu, SpeeChain, FROST, RoentGen-v2, DigiFace, OOV-EWC, 2310.00706, 2406.08568, FantasyTalking2, VisualSpeaker, HI-TransPA | various | not re-opened; abstract/secondary only; not used as evidence |

## References

1. Ge et al., arXiv 2503.18108. https://arxiv.org/html/2503.18108
2. Li et al., arXiv 2505.19495. https://arxiv.org/html/2505.19495v2
3. Minixhofer, Klejch, Bell, arXiv 2410.12279. https://arxiv.org/html/2410.12279v1
4. Wagner et al., arXiv 2505.12991. https://arxiv.org/html/2505.12991v1
5. Singh et al., Interspeech 2026, arXiv 2606.19823. https://arxiv.org/abs/2606.19823
6. Ngo et al., arXiv 2508.06391. https://arxiv.org/html/2508.06391v1
7. Buitrago, Hernando, arXiv 2603.08249. https://arxiv.org/html/2603.08249
8. Wang et al., TalkLip, CVPR 2023, arXiv 2303.17480. https://arxiv.org/html/2303.17480
9. Liu et al., arXiv 2306.00998. https://arxiv.org/html/2306.00998
10. Ravuri, Vinyals, NeurIPS 2019, arXiv 1905.10887. https://arxiv.org/html/1905.10887
11. Minixhofer et al., arXiv 2310.00706. https://arxiv.org/abs/2310.00706
12. Unverified pointers: 2606.29031, 2604.27273, 2312.02253, 2511.23369, 2301.02966, 2609.29988, 2508.16783, 2011.11564 (all at https://arxiv.org/abs/ID).
