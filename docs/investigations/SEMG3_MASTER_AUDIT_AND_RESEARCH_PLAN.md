# semg3 synthetic video: master audit and research plan

Version 1.0 · 2026-12-12 · documentation only

This document consolidates seven sources into one reference for anyone joining the semg3 synthetic-video work. It replaces none of them. The original audit, report and pre-registration stay unchanged at their paths (Appendix A). No experimental code, pre-registration, cluster job or historical result was modified while writing it. Every number from the Torch cluster was produced by read-only commands (Appendix F).

## 0. How to read this document

### 0.1 Evidence labels

Every factual statement carries one of these labels where its status is not obvious from context.

| Label | Meaning |
|---|---|
| **[V]** | Independently verified for this document on 2026-12-12, by reading the code or counting artifacts on Torch (commands in Appendix F) |
| **[R]** | Reproduced by the December 4 audit with a laptop fixture running the project's own code |
| **[L]** | Recorded in the project ledger (`PLAN.md`) or an earlier report; not re-derived here |
| **[C]** | Claim of the independent review that this document could not reproduce exactly; the discrepancy is stated |
| **[P]** | Proposed correction or method; not implemented |
| **[H]** | Research hypothesis; needs a test |

### 0.2 Sources

| ID | Source | Location | SHA-256 (first 16) |
|---|---|---|---|
| S1 | December 4 engineering and experiment audit | [`/Users/preyansh/TREX/auto-avsr/SEMG3_SYNTHETIC_VIDEO_AUDIT.md`](/Users/preyansh/TREX/auto-avsr/SEMG3_SYNTHETIC_VIDEO_AUDIT.md) | `696e31f089d9f466` |
| S2 | AI-assisted December 11 audit and literature review | [`synvid-audit-similarity-2026-12-11.md`](synvid-audit-similarity-2026-12-11.md) | `8b0117744e113b5d` |
| S3 | AI-assisted December 12 pre-registered evaluation protocol | [`PLAN.md` §8.1](../../PLAN.md#L4053), verbatim in Appendix B | (PLAN.md) `5848873677901204` |
| S4 | Independent code and statistical review (consolidation plan "Astra") | `/Users/preyansh/Downloads/PLAN (1).md` | `e423aed76415c727` |
| S5 | Findings verified against experimental artifacts on Torch | This document, §3, §6, Appendix F | — |
| S6 | Additional independent literature research | This document, §8 | — |
| S7 | Historical experiment ledger | [`PLAN.md`](../../PLAN.md) §4–§8, [`asr_aug/synvid/README.md`](../../asr_aug/synvid/README.md), per-experiment `results.md` files | — |

Working tree: `/Users/preyansh/TREX/auto-avsr-realtime`, branch `synvid-a22-meeting`, commit `ea1153620ffc16f52edae00a1b25fb3b78dbe7ec`, plus the untracked experiment directories listed in §6 (E8). Code links below point into this tree. Cluster paths are on Torch under `/scratch/pa2753/synvid/` unless stated.

### 0.3 Terms used throughout

**semg3** is the participant code. **Goal 1** (since 2026-12-11 the main goal) is synthetic semg3 video whose distribution is as close as possible to the patient's real video. **Goal 2** is lower word error rate (WER) on the patient's real home recordings. **B70** is the 70-sentence generator benchmark: `heldout30` plus `conf40`. **J** is the patient-tuned lip reader used as a judge; the **stock** judge is public USR 2.0 Huge. **ApNet** is a small regressor that predicts mouth opening from the 96×96 crop. **Devcrop** is the phone-pipeline mouth crop with per-frame landmarks. The recipes **zs2, k1a, C4, V4, V5, V7, S8b, S8c, C2, C2X, hh** are defined in §5 and Appendix E.

---

## 1. Executive summary

### 1.1 Current situation

The project has run about twenty experiment families since 2026-11-10 (§5). The generator improved greatly by the measure it was tuned on: on B70 the patient-tuned judge's error fell from 0.418 for the two-stage zero-shot generator to 0.165 for V7, against 0.078 for the patient's own clips [L]. No synthetic arm has improved recognition of the patient's home recordings. At a 10–30 % synthetic share the chain readouts were "no change" or "harm" (+12 to +43 errors on 1,116 words), and the C2 harm replicated on new training seeds [L].

On 2026-12-11 the goal changed. Synthetic video is now judged by its similarity to the real data distribution and not by WER [L]. The project has no distribution-similarity measure yet. Fable's report (S2) designed a factorised scorecard and Fable pre-registered it as `PLAN.md` §8.1 (S3). Nothing has been built or run under §8.1. One job family from the old goal is still running on Torch: the P5 conversational-pool gate (chunks c12 and c13 at the time of writing) [V].

### 1.2 Strongest findings

1. **§8.1 measures mouth opening with the wrong landmarks.** [V] Its articulation factor takes the aperture from devcrop points 11 and 17. In the 28-point layout these are 68-point landmarks 51 and 57, the outer lip midline. The inner lips are points 22 and 26 (landmarks 62 and 66), which is also how the stored `aperture` field is computed. On heldout30 the closed-mouth (5th percentile) outer distance is 0.35–0.42 mouth widths; the inner distance is 0.006–0.023. The outer measure therefore tracks lip thickness and never reaches zero (§6, C1).
2. **Part of the largest recorded "timing gap" is a measurement artefact.** [V] The three-frame smoothing filter pads with zeros, so a mouth that is slightly open at the first or last frame shows false motion there. Re-measuring heldout30 seed 1 with edge-replicate padding moves the median trailing stillness of C4 from 0.04 s to 0.40 s and of V7 from 0.04 s to 0.16 s; real clips stay at 0.76 s. Clips whose activity runs to the last frame fall from 15/29 to 4/29 (C4) and from 23/29 to 6/29 (V7). The gap is real but smaller than recorded. With the outer-lip measure of finding 1, every clip would show edge activity (§6, C2).
3. **The generator was trained on clips cut short after speech.** [V] 337 of the 359 S8b LoRA training clips were trimmed to the first 8k+1 frames after the last word plus six frames. The kept stillness after the last word has a median of 0.28 s (maximum 0.48 s), against 0.56 s in the source recordings. This is a plausible cause of the generator's short tails [H] (§6, C5).
4. **The instrument behind every historical articulation number was trained on part of the benchmark.** [V] ApNet's training pack holds 31 of the 40 conf40 real clips, which is 31 of the 69 paired B70 sentences. On those sentences the real side is measured in-sample and the synthetic side out-of-sample (§6, C3).
5. **The benchmark does not look like the patient's data.** [V] All 70 B70 first frames come from one MacBook session, and the real B70 clips are 57 MacBook, 13 iPhone read speech and no home recordings. Across the 1,414 identified recordings, MacBook clips are 49.9 % and handheld home clips 13.6 % (§3).
6. **The audio check selects sentences.** [V] For the 1,200-prompt V7 pool the drop rate rises from 7.9 % for 1–4-word sentences to 25.2 % for 11 words or more. The retry with a new seed means a "seed 1" run is not seed-matched across recipes for the retried sentences (§6, C7).
7. **"Matches real" has meant "no difference detected".** [V] The articulation readout labels a contrast "matches" when the confidence interval includes zero and the point difference is under 10 % (§6, C8). That is not an equivalence test.

None of these defects changes a recorded downstream WER result. The recognisers, judges and WER scorers do not use ApNet, the activity filter or the landmark aperture. They do affect generator-selection decisions that used timing or ApNet speed: the end-silence closure, the V5 and retime readings, and the V7 tie-break [V] (§5).

### 1.3 Priorities

1. **Fix and validate the instruments before computing any distance.** Inner-lip aperture, edge-safe smoothing, a validated activity detector, out-of-sample instruments, and a target distribution that matches the patient's data (§6.3 checklist, §10).
2. **Re-evaluate the clips already on disk.** Seven comparisons need no generation (§11, priorities 1–7).
3. **Amend §8.1 before building it.** Done: amendment §8.1b was adopted on 2026-12-12 and written into [`PLAN.md`](../../PLAN.md#L4127) (summary in Appendix C). §8.1 stays as the historical record in Appendix B.
4. **Generate again only after that.** First a controlled timing pilot (priority 8), then personalised motion conditioning as longer-term research (priority 9).

### 1.4 Recommended direction

Judge synthetic video with a factorised similarity profile. Mouth appearance, articulation and timing distances are the primary measurements, each scaled between a real-versus-real floor and a far anchor. A real-versus-synthetic classifier, generic video features, camera motion and audio–visual onset are reported as diagnostics or supporting assessments, not in the ranking. WER is excluded from quality selection, including tie-breaks. A small blinded human comparison validates the automated measurements. Aggregate distribution matching is necessary but not sufficient, so sentence-conditional measures sit beside it (§9.6).

---

## 2. Research objective

### 2.1 What "realistic synthetic semg3 video" means

Let $T$ be a stated population of the patient's real recordings, for example all eligible recordings in their observed proportions, or one source such as handheld home video. Let $X$ be a set of generated clips with known text. $X$ is **realistic with respect to $T$** when four conditions hold.

1. **Marginal similarity.** The distributions of mouth appearance, articulation and timing features in $X$ are within the real-versus-real floor of $T$. The floor is the distance between two disjoint halves of real data of the same size (§9.4).
2. **Conditional (sentence-specific) fidelity.** For a given sentence, the generated articulation trajectory is as close to the patient's real performance of that sentence as another real performance would be.
3. **Coverage and diversity.** $X$ covers the range of $T$ (all sources, speaking rates and mouth shapes) and repeated generations of one sentence vary about as much as repeated real takes.
4. **No copying.** Generated clips are not near-duplicates of the generator's training clips beyond what a held-out real sample would show.

Each condition is measured against each target separately and against the pooled target (§3.6).

### 2.2 Separation from recognition performance

Readability (judge WER on generated clips) and downstream WER (patient model on home clips) are excluded from the definition and from every quality decision. The project's own records show why:

- G0 read better than real (0.142 against 0.231) while blurry and slow [L] (`PLAN.md` §7.1).
- Retiming zero-shot clips to the real pace raised the judge's error from 0.314 to 0.371 [L] (§7.7). The more patient-like clip read worse.
- V7 won the WER-based pick and opens the mouth 1.25–1.36 times wider than the patient; C4 matched the opening [L] (§7.31.2).
- In image generation, FID correlates at 0.16 with downstream classifier accuracy [L] (arXiv:1905.10887, verified in the 2026-11-28 review).

Whether realistic video later helps recognition is a separate question (goal 2). It is answered by its own pre-registered experiment once a recipe passes the goal-1 criteria, never by feeding WER back into the similarity score.

### 2.3 In scope and out of scope

In scope: measurement of existing clips, instrument validation, metric calibration, a controlled generation pilot after re-evaluation, and research on personalised motion conditioning. Out of scope: new WER arms before a recipe passes the similarity criteria, from-scratch generators (ruled out on 2026-11-22), and any movement of patient video off Torch except generation inputs to BigPurple, which the user approved on 2026-11-24.

---

## 3. Real dataset inventory

### 3.1 Sessions and recordings [V]

Counts come from the session descriptions and manifests in the patient data tree on Torch (read-only) and from the project's split manifests.

| Source key | Session | Dates | Device and view | Labelled recordings | Split or role | Restrictions |
|---|---|---|---|---|---|---|
| `s3` | `2026-10-15_w50s350` | 2026-10-15 | MacBook webcam, 1920×1080 landscape, H.264, ~29.8 fps variable | 350 formal takes (+5 warm-up, 3 superseded redos archived) | train 240, test 30, OOV 50, val 30 | — |
| Rainbow | same session | 2026-10-15 | MacBook | 6 takes | test-only | Never trained or used for selection (user rule 2026-10-18) |
| `s3ov` | `2026-10-22_openvocab-v3.3` | 2026-10-22 | MacBook (254/262 train clips native; 8 re-encoded at 25 fps) | 350 | train 262, val 35, test 53 (official split, never modified) | — |
| `real` | `2026-10-22_convey-live` | 2026-10-22 | iPhone 15 Pro, portrait, conversation in the Convey app | 117 (+190 unlabelled) | training pool (112 after 5 text-equals-eval drops) | Unlabelled 190: statistics only, no training (user 2026-10-27); 96/117 labels equal the app output |
| `v34` | `2026-10-28_openvocab-v3.4` | 2026-10-28 | iPhone 17 Pro, portrait 1080×1920, + second "Pocket" view | 398 | train 298, val 43, test 57 (locked) | test57 is the offline guardrail; val43 never used for training |
| `home` | `2026-10-28_home-talk-labeled` | 2026-10-28 to 2026-11-04 (7 days) | Patient's own iPhone 17 Pro, handheld, real use | 229 with video, 197 labelled sentences; 193 in the test set | primary downstream test set | Contains family names (project use only); day-fold rule for any selection use (§3.6) |

**Total labelled recordings: 1,414** = 350 + 6 + 350 + 117 + 398 + 193. The independent review's figure of 1,414 [C] reconstructs exactly with this definition. The project's split manifests contain 1,365 unique take identifiers [V]; the 43 v3.4 validation takes and the 6 Rainbow takes are not in them.

### 3.2 Source proportions

| Group | Recordings | Share of 1,414 |
|---|---|---|
| MacBook read speech (`s3` + Rainbow + `s3ov`) | 706 | 49.9 % |
| iPhone 17 Pro read speech (`v34`) | 398 | 28.1 % |
| iPhone 15 Pro conversation (`real`) | 117 | 8.3 % |
| Handheld home use (`home`) | 193 | 13.6 % |

### 3.3 Recording conditions per source [L]

From `PLAN.md` §7.6 (S2 device audit) and §7.31.3 (H0), medians over clips.

| Source | Mouth width (px) | Devcrop scale | Contrast (devcrop) | Brightness | Jitter (mouth widths per frame) | Drift (mouth widths) | Mouth / frame short side |
|---|---|---|---|---|---|---|---|
| `s3` MacBook | 137 | 0.32 | 23.3 | 86 | 0.012 | 0.049 | 0.127 |
| `s3ov` MacBook | 152 | 0.28 | 25.5 | 96 | — | — | — |
| `v34` iPhone | 162 | 0.31 | 24.4 | 81 | — | — | — |
| `real` iPhone conversation | 274 | 0.18 | 31.1 | 85 | 0.040 | 0.108 | 0.254 |
| `home` handheld | 238 | — | — | — | 0.042 | 0.182 | 0.220 |
| synthetic V7 (MacBook frames) | 96 | — | — | — | 0.025 | 0.108 | 0.125 |
| synthetic C2 (home frames) | 160 | — | — | — | 0.021 | 0.101 | 0.209 |

Home video is handheld on every day: 3.6 times the MacBook jitter and 3.7 times its drift [L].

### 3.4 Evaluation restrictions

- `home` (193 clips, 1,116 words) is the primary downstream test. A change of eight errors is about 0.72 WER points [L].
- `test57` (v3.4 test) is an offline guardrail; it shares a session with the 296 extra-real training rows [L].
- B70 sentence text is excluded from J's training split: 57 rows were removed (28 `s3`, 28 `s3ov`, 1 `real`) [V] ([`a22/j_prep.py`](../../asr_aug/synvid/a22/j_prep.py)).
- Patient frames stay on Torch; BigPurple may receive generation inputs only; no patient media in git [L].

### 3.5 Composition of the B70 benchmark [V]

| Set | Real clips by source | First frames |
|---|---|---|
| heldout30 | `s3` 8, `s3ov` 9, `v34` 9, `real` 4 | 30 distinct, all from `s3` |
| conf40 | `s3` 20, `s3ov` 20 | 40 distinct, all from `s3` |
| B70 | MacBook 57 (81 %), iPhone 13 (19 %), home 0 | 70 distinct, one MacBook session |

One heldout30 sentence fails the generated-audio check in every recipe, so paired analyses use 69 sentences [V]. Against the population in §3.2, B70 over-represents MacBook read speech (81 % against 49.9 %) and omits home video (0 % against 13.6 %).

### 3.6 Reference distributions recommended for similarity

| Reference | Definition | Use |
|---|---|---|
| **T_all** | All eligible labelled recordings, weighted to the observed proportions of §3.2 | Pooled primary target |
| T_mac | MacBook read speech (`s3`, `s3ov`) excluding B70 text | Per-source target; matches the generator's first-frame device |
| T_iph | `v34` (excluding test57 for selection) | Per-source target |
| T_conv | `real` conversation | Per-source target |
| T_home | `home`, used by day fold: select on one fold, confirm on the other (fold 1 = 10-28, 10-29, 11-02; fold 2 = 10-30, 10-31, 11-03, 11-04, as in [`a31/h1/h1_warp.py`](../../asr_aug/synvid/a31/h1/h1_warp.py)) | Per-source target |
| R0 | Real B70 clips, by device | Paired floor for B70 recipes |

Excluded from every reference: Rainbow (test-only). The 190 unlabelled conversation clips may enter label-free appearance and camera statistics only if the user confirms that "statistics only" covers this use; until then they are left out.

**Why T_all needs care.** Using home clips to select a generator turns them into a development set for goal 1. If a goal-2 experiment later evaluates on the same clips, the evaluation is no longer independent. The day-fold rule above, already used by C2 and H1, keeps one fold untouched for each selection.

---

## 4. Synthetic generation pipeline

### 4.1 Overview

```mermaid
flowchart LR
  A[Text corpus<br/>TM1, SBCSAE, DailyDialog, P5] --> B[Item builder<br/>first frame, prompt, length rule]
  B --> C[LTX-2.5 generation<br/>one- or two-stage, LoRA, prompt, CFG]
  C --> D[Audio check<br/>Whisper large-v3 exact match]
  D -- fail --> C2[Retry with seed + 1]
  C2 --> D
  D -- first pass kept --> E[Devcrop<br/>MediaPipe, 28 points, EMA, affine, 96x96]
  E --> F[Validity<br/>at most 5 % frames missing]
  F --> G[Crop mp4 crf 12]
  G --> H[Judges: stock, J]
  G --> I[ApNet metrics g4.py]
  F --> J[Training manifests<br/>share sampler]
  F --> K[Post-hoc: retime, H1 warp, C1O outpaint]
```

### 4.2 Stage by stage

| Stage | What happens | Code | Verified properties and known issues |
|---|---|---|---|
| Text | Public conversational sentences cleaned and normalised; B70 texts and patient roles excluded | [`a22/x_prep.py`](../../asr_aug/synvid/a22/x_prep.py), [`a22/x_items.py`](../../asr_aug/synvid/a22/x_items.py) | Numeric normalisation distorts decimals and currency [R] (E5); exclusion list fails open [R] (E4). Pool drop rates are equal across corpora (TM1 12.7 %, SBCSAE 12.1 %) [V] |
| First frame | Square of side min(W, H) around the mouth from a real clip ("template"), scaled to 768×768 | `a21/a21_gate_prep.py`, [`a27/c2_frames.py`](../../asr_aug/synvid/a27/c2_frames.py) | B70: 70 distinct `s3` templates. V7 pool: 217 distinct `s3` templates, each reused up to 6 times. C2: 90 and 101 home frames per fold [V]/[L] |
| Prompt | Fixed template; V7 adds the articulation wording | `a24/s5_items.py` | The template asks for a static camera and still head, which produces the low synthetic jitter [L] |
| Length | Fixed rule of about 0.45 × words + 1 s, rounded to 8k+1 frames | items `frames_8k1` | Fills the clip with speech; V5 (DurationHead) and endsil change it |
| Generation | LTX-2.5; two-stage (384 px + upsampler) or one-stage at 768; LoRA S8b or S8c; seed | [`a24/ltx_run.py`](../../asr_aug/synvid/a24/ltx_run.py) | Skips existing outputs by sentence and seed; writes `settings.json` only if absent [R] (E3). Frame 0 is 25 % less sharp than its input; the first 10 % stays soft; the face grows ~23 % [L] |
| Audio check | Whisper large-v3 on the generated soundtrack must equal the normalised text | [`a21/a21_check.py`](../../asr_aug/synvid/a21/a21_check.py) | Checks the audio, not the lips. Drop rate rises with length [V] (C7) |
| Retry | Failed sentences regenerated with seed + 1; first passing attempt kept | [`a24/gate.sbatch:23`](../../asr_aug/synvid/a24/gate.sbatch#L23), [`a21/a21_post.py:16`](../../asr_aug/synvid/a21/a21_post.py#L16) | B70: 0–4 retries per recipe out of 210 attempts; C2 70 and C2X 78 retries out of 2,400 [V] |
| Devcrop | MediaPipe FaceLandmarker → 28-point USR2 layout → causal EMA (`ema_alpha` 0.8) → partial affine to mean face → 96×96 grey | `devcrop.py` (cluster, read-only deliverable) | Stored keys: `gray96, missing, matrix, center, points, aperture, pts, width, height`. The docstring promises unsmoothed `raw` landmarks but they are not stored [V] (C11). `aperture` = inner-lip distance (points 22–26) over mouth width in the aligned frame [V] |
| Crop workers | Four background devcrop shards | [`a24/gate.sbatch:25`](../../asr_aug/synvid/a24/gate.sbatch#L25) | Bare `wait` hides a failed shard [R] (E2) |
| Validity | Clip valid if at most 5 % of frames lack a face | [`a21/a21_post.py`](../../asr_aug/synvid/a21/a21_post.py) | C1 home-frame crops: 175/207 valid [L] |
| Judge and metrics | Stock and J lip readers; ApNet opening, speed, seconds per word; Laplacian sharpness | [`judge.py`](../../asr_aug/synvid/judge.py), [`t2m2/g4.py`](../../asr_aug/synvid/t2m2/g4.py) | ApNet training overlap (C3); zero padding (C2); sharpness tracks face scale (C12) |
| Training use | Synthetic rows mixed into the recogniser's sampler at a fixed share | [`a22/patch_d.py`](../../asr_aug/synvid/a22/patch_d.py) | Fixed-compute mixing changes real exposure with share [R] (S1 item 5) |

### 4.3 The generator's fine-tuning data (LoRA) [V]

The current generators use the **S8b** LoRA: 359 iPhone clips (70 `real` conversation + 289 `v34`), cut by [`a24/s8_data.py`](../../asr_aug/synvid/a24/s8_data.py) and `a21/a21_lora_data.py`.

- **Framing.** A square of side min(W, H) centred on the mouth position, computed by mapping the fixed crop point (48, 48) back to the source. That point is not the mouth in every frame; the ledger records the mouth below the image in 59 of the 70 conversation clips [L] (C6). S8c re-cut the same 359 clips with the observed mouth centre ([`a26/s8c_data.py`](../../asr_aug/synvid/a26/s8c_data.py)).
- **Length.** F = the smallest 8k+1 ≥ last-word end + 6 frames, capped at the clip. 337 of 359 clips are shortened (57 `real`, 280 `v34`); the median stillness kept after the last word is 0.28 s, at most 0.48 s; the source has a median of 0.56 s (C5).
- **Device.** iPhone only; adding the MacBook clips (S8a, 841 clips) cancelled the readability gain [L].

---

## 5. Historical experiments

### 5.1 How to read the ledger

The table lists every experiment family that bears on synthetic semg3 video, with its hypothesis, configuration, recorded outcome, limitations and its standing under the new objective. Numbers are from `PLAN.md` [L] unless marked. "Chain" is the recogniser with language-model re-ranking; "plain" is the recogniser alone. Error counts are on the 193 home clips (1,116 words) unless stated. Negative and contradictory results are kept.

### 5.2 Ledger

| # | Family (PLAN section) | Hypothesis | Configuration | Recorded outcome | Limitations | Under the new objective |
|---|---|---|---|---|---|---|
| 1 | Targeted vocabulary, V0/v1 and A18 (§4, `v1/results.md`, `a18/results.md`) | Video of withheld words reduces errors on those words | Purpose-built split; real video, synthesised audio branch, generated video doses | Real video −7 target errors over 3 seeds (CI −15 to −1); audio branch −1 (−5 to +2); replication: every generated dose and the real control 18 against 23 | Small target counts; the real-video contrast touched zero at its CI edge | Unchanged. Not a similarity experiment. Shows real mouth motion can carry information |
| 2 | Early lip-sync and word splicing, A19–A20 (§4–§6) | Audio-driven lip-sync or spliced real words give usable training video | LatentSync, KeySync, splice | Failed readability gates; random-sentence pilot +29 home errors over 5 seeds (−16 to +74) | Judged on WER only | LatentSync and KeySync clips, if still on disk, could be re-scored for similarity (descriptive) |
| 3 | G0 text-to-mouth from scratch, t2m2 (§4.3, §7.1) | A small generator conditioned on phonemes renders readable mouths | DualLip-style model trained on pool clips | Judge 0.142 against real 0.231; sharpness 0.52 (confounded with face scale); downstream missed its target | Reads better than real while blurry and slow | Closed (no from-scratch generators, 2026-11-22) |
| 4 | LTX-2.5 zero-shot and TTS LoRA, A21 (§6.6, `a21/results.md`) | A pretrained text-and-frame video model gives transferable clips | Zero-shot gate; LoRA on 725 clips with TTS audio, 12-setting sweep | Gate passed; 94 retained clips +35 home errors (−11 to +82); open-vocabulary read set +16 (+1 to +34); no LoRA beat zero-shot 0.314 | Single seeds (seed SD later found to be 0.09) | Closed for WER. Zero-shot two-stage clips serve as the far anchor |
| 5 | Other generators, round 2 (§6, §7.1) | Audio-driven LTX, MOVA or Wan2.2-S2V are better | Zero-shot | Readability 0.753, 0.738, 0.964; mouth range below band; killed | Zero-shot only, before any patient LoRA existed | Audio-driven generation with a patient LoRA remains untested (§12) |
| 6 | Pipeline audit, seed noise, knobs and LoRAs, S1–S9 (§7.6–§7.11) | Processing bugs, device, timing or fine-tuning explain the gap | Stage audit; seeds 1/3/5; K1–K10; S8a/S8b; combinations | No processing bug; zero-shot seed SD 0.09 (seed 1 was lucky); one-stage −0.15; S8b moves mouth motion toward the patient; **C4** (S8b + one-stage) 0.213 against real 0.231 | Selected on the same 30 sentences (winner's curse) | Keep the audit. C4 is a candidate for re-scoring (§11) |
| 7 | C4 confirmation, conf40 (§7.12) | C4's gain was not selection luck | 40 new MacBook sentences, 3 seeds | C4 − zero-shot −0.251; real 0.158 | Readability criterion | Confirms readability only |
| 8 | Onset, pace and detail, P1/P2 (§7.13) | The generated speaker starts late and lacks detail | ApNet timing; blur/sharpen probes | Audio onset ~0.6 s against 0.04 s; active span ~1 s longer; detail does not change the stock judge (all below 0.05) | Timing uses zero-padded smoothing (C2) and ApNet (C3) | **Re-measure** with corrected instruments; audio onset is unaffected by the padding defect |
| 9 | Generation changes V1–V5 (§7.13) | iPhone frames, LoRA strength, longer training, CFG or DurationHead improve C4 | heldout30, 3 seeds | None moved speed by ≥ 10 %; V5 reached real pace (0.429 s/word) with readability +0.133 | Closed on readability | **Reopen V5** for similarity (priority 4) |
| 10 | End-silence guide, endsil 0.6 and 1.0 (§7.16) | A closed-mouth end guide restores real tails | heldout30, 3 seeds | Tail 1.08–1.20 s (overshoot), pace 0.35 s/word, speed inside speech up; readability +0.16 to +0.25; closed | Closed on readability; tails measured with the padding defect | **Reopen** for similarity (priority 4) |
| 11 | Post-hoc retime and downstream screens, c4rt/c4s100/v4s100 (§7.14–§7.15a) | Better generator clips lower home WER | 100 clips, 5 seeds, runs2 base | c4s100 +35 (CI +2 to +72) harm; c4rt +38 harm; retime alone +3 | One base recipe | WER result stands. Retimed clips can be re-scored for timing similarity (descriptive) |
| 12 | Dose ladder, Tianyu base, pre-training (§7.17–§7.19) | More synthetic clips or a better base help | 97–532 clips; v1.8 split; pre-train then fine-tune | Harm grows with dose; 296 real v3.4 clips (TRall) also give no gain; pre-training +1 | — | Unchanged |
| 13 | Two last goal-1 checks and V7 (§7.20) | An articulation prompt speeds the mouth | conf40, 3 seeds | V7 speed 2.49 against C4 1.88 (+33 %) and real 2.29; readability unchanged | "Speed" mixes amplitude and pace | Superseded by §7.31.2: V7's speed match comes from a wider mouth |
| 14 | B70 benchmark, J judge, generator pick, C1, D mixtures (§7.22) | A patient-tuned judge separates recipes; V7 at 10–30 % helps | 12 recipes × 3 seeds; J trained without B70 text; D arms | J: V7 0.165, V4 0.168, C4 0.207, k1a 0.270, zs2 0.418, real 0.078; pick V7 by ApNet-speed tie-break; C1 home frames 0.368; D30_1k2 chain +4 (−7 to +15) | Pick and tie-break on WER and ApNet speed (C2, C3); Spearman with random tie-breaks (E7) | Historical ranking is **descriptive only**; the tie-break is affected by C2/C3 |
| 15 | Non-synthetic screeners T1–T8 (§7.23) | Decoder, BN refresh, wedge augmentation, ensembles or a bigger LM help | — | All fail or no change; wedge augmentation pooled −1 (−18 to +16) | — | Out of scope |
| 16 | Meeting gaps L/R/W/S/P (§7.24) | Lighting, learning rate, freezing or a longer schedule explain the day effect or rescue synthetic | 16+ arms | Lighting not detected; D30 at lr 1e-5 harm +22; freezing on synthetic harm; W1 bug (λ 0.05/0.03 instead of 0.5/0.3) fixed, rerun no change | Many arms on one reference | Unchanged |
| 17 | C1O outpainting and R re-crop (§7.25) | MacBook framing on home frames recovers C1's loss | J on B70 | O − C4 +0.086 fail; R − C1 −0.148 (−0.210 to −0.087); O − R +0.073 | Causal reading over-stated (S1 item 4) | R is a framing-corrected recipe worth one similarity look |
| 18 | v3.4 base B and G1 2×2 S8b/S8c (§7.26) | Corrected LoRA crops help | J on B70 | s8cx − c4 −0.021 (−0.059 to +0.018) not detected | WER criterion | **Re-score S8b against S8c** for similarity (priority 3) |
| 19 | B-port, 48 trainings on base B (§7.26b) | Earlier arm effects transfer to base B | BigPurple | D30_tail −6 at screen, +5 (−6.5 to +18) in replication | Single-soup screens | Unchanged |
| 20 | C2 home first frames (§7.27, §7.27a) | Home frames make synthetic clips transfer | Day-fold rule; 30 % and 10 % | Harm +17 (30 %), +12 (10 %), replication +26; not separable from MacBook-frame control | Whole-recipe comparison; survivor sets differ | C2 clips are the base for priorities 3 and 6 |
| 21 | Decode replication (§7.28) | Tianyu's decode explains the gap to the deployed 81 | 2×2 model × decode | Stop at gate B; gate amended after the result (post hoc) | Post-hoc amendment | Out of scope |
| 22 | Leave-one-day-out, LODO (§7.29) | Home data from more days generalises to a new day | Matched random-split control | Screen −8, replication −6: inconclusive | Soup-level noise SD 6.3 | Out of scope |
| 23 | MIX share ladder (§7.30) | Share and real weight interact | Plan only | Not run | Fixed-compute confound (S1 item 5) | Not run; remains closed |
| 24 | Articulation, handheld, wedge, C2X, defect probes, P5 (§7.31) | V7 matches the patient; camera motion or crop fixes help; P5 text helps | ApNet articulation on 69 B70 sentences; H0/H1; LX; D views; P5 | V7 opening 1.25–1.36× real, pace 1.58× slower, speed matches; C4 opening matches, speed 0.78×; H1 LH − LS +4 (−3 to +12); LX − LS +4 (−2 to +10); blur, low-pass and stutter cost the fine-tuned reader +66, +27, +19 errors; P5 running | ApNet (C3), zero padding (C2), "matches" rule (C8) | **Re-measure §7.31.2** with inner landmarks and corrected smoothing (priority 2) |
| 25 | Audit, report and pre-registration (§8, §8.1) | A factorised similarity scorecard can rank recipes without WER | Design only | Not built | Defects C1, C2, C4 in the design (§6) | Amended proposal in Appendix C |

### 5.3 Contradictions kept on record

| Apparent contradiction | Resolution |
|---|---|
| "Timing is not what limits readability" (§7.7, §7.11) against "the largest measured gaps are timing gaps" (S2 §1) | Both hold under their own objective. Timing barely moved the judge's WER; under the similarity objective timing is a primary gap. The size of the tail gap was overstated by the padding defect (C2) |
| "Fine detail does not matter to the judge" (§7.13 P2) against "blur costs +66 errors" (§7.31.7a) | Different readers and data. P2 used the zero-shot judge on generated clips; the defect probes used the fine-tuned recogniser on real home clips |
| "V7 matches real speed" (§7.20) against "V7 does not match the patient's articulation" (§7.31.2) | The speed statistic is the 95th percentile of opening velocity, which mixes amplitude and pace. A wider mouth at a slower pace gives the same value |
| "Framing was not the cause" (§7.25 frozen reading) against R recovering the whole C1 loss | The frozen wording referred to O. R shows that crop geometry mattered; size, placement and generated surround were never varied one at a time |

---

## 6. Engineering audit

### 6.1 Unified issue register: critical measurement and experimental issues

Ordered by research impact: how much each defect could change a goal-1 decision.

| ID | Issue | Severity | Evidence | Affected | Consequence | Correction [P] | Verification |
|---|---|---|---|---|---|---|---|
| **C1** | §8.1 F2/F3 take the aperture from outer-lip points 11/17 | Critical | [V] `devcrop.py` maps 20 mouth points to 68-point 48–67 at indices 8–27 and computes the stored aperture as `mo[14]−mo[18]` (62–66). Points 11/17 are 51/57. Closed-mouth p5 outer/inner ratio on heldout30: real 0.354/0.006, C4 0.395/0.009, V7 0.419/0.023, endsil 0.6 0.367/0.006 | §8.1 F2, F3; any reuse of [`a31/handheld.py`](../../asr_aug/synvid/a31/handheld.py) points as aperture (its own pitch proxy is intended) | Aperture never reaches zero; adds lip thickness, which differs between real and generated faces; combined with C2, every clip shows edge activity | Use points 22/26 (inner) or the stored `aperture`; report width (8–14), outer height (11–17) and lip thickness separately | Unit test on the 28-point layout; planted closure fixture; check that real p5 inner aperture is near zero |
| **C2** | Zero-padded three-frame smoothing creates false motion at clip edges | Critical | [R] constant aperture 0.3 for 100 frames gives 3.96 s "active". [V] heldout30 seed 1, zero versus edge padding: real tail 0.76/0.76 s; C4 0.04/0.40 s; V7 0.04/0.16 s; endsil 0.6 1.08/1.08 s. Activity ending at the last frame: real 4→2, C4 15→4, V7 23→6 of 29–30 | [`g4.py:103`](../../asr_aug/synvid/t2m2/g4.py#L103), [`a24/pace13.py:53`](../../asr_aug/synvid/a24/pace13.py#L53), [`a24/es_collect.py:21`](../../asr_aug/synvid/a24/es_collect.py#L21), [`a31/artic.py:51`](../../asr_aug/synvid/a31/artic.py#L51), `a24/retime.py`; the activity threshold itself (computed with the same filter in [`g4.py:122`](../../asr_aug/synvid/t2m2/g4.py#L122)); §8.1 F3 | Lead and tail biased toward zero when the mouth is not fully closed at the edges, which is more common in generated clips; spw, speed_act and open_act inherit the span; in §8.1 the edge spikes (about 4 of ~80 frames per clip) can set the 95th percentile that defines the threshold [H] | Smooth with edge-replicate or valid-only windows; require sustained activity (e.g. ≥ 3 frames above threshold); define the empty case; recompute the threshold on the corrected filter | Fixtures: constant, single pulse, two bursts, quiet tail, open-at-edge; re-run real and generated distributions side by side; list verdicts that change |
| **C3** | The measurement model was trained on benchmark clips | Critical | [V] ApNet's training pack (`t2m2/gen/pack.pt`, 582 training clips) contains 31 of the 40 conf40 real clips (2 more in its validation split) and none of heldout30 → 31 of 69 paired B70 sentences. ApNet was trained on real frames only; its validation split is random over pooled frames ([`g4.py:82`](../../asr_aug/synvid/t2m2/g4.py#L82)) | Every ApNet number: §7.1–§7.31.2 opening, speed, spw, lead, tail; the V7 tie-break; the 300-clip activity reference | Real side in-sample, synthetic side out-of-sample: real error smaller, so differences can be inflated or masked; validation correlation measures interpolation | Retire ApNet for goal 1; use landmarks; if ApNet is kept, retrain with clip- and session-level splits excluding every benchmark and reference clip, and validate on generated frames | Overlap audit as a hard check in every scorer; ApNet versus inner-landmark agreement reported separately for real and generated clips |
| **C4** | Benchmark composition does not match the real population | Critical | [V] B70 real = 57 MacBook, 13 iPhone, 0 home; all 70 first frames from `s3`. Population: MacBook 49.9 %, home 13.6 % | B70 gates, §8.1 (T_mac primary, home secondary) | A recipe can win on MacBook read speech and still be far from the patient's other conditions; device differences mix into the generator gap (heldout30 is 17 MacBook / 13 iPhone) | Report every factor per source and for T_all; device-matched floors; day-fold use of home | Composition table printed by every readout |
| **C5** | 337 of 359 generator training clips were shortened | Critical | [V] Render records against video alignments: kept post-speech stillness median 0.28 s (max 0.48 s) against 0.56 s in the source | S8b, S8c and every recipe built on them (C4, V4, V5, V7, C2, C2X, P5) | The LoRA never sees a long silent ending; plausible cause of short generated tails [H] | Re-cut LoRA clips with the full natural tail (or a sampled tail matching the real distribution); record F and source length per clip | Distribution of post-speech stillness in the LoRA set equals the source; pilot (priority 8) tests the effect |
| **C6** | Historical phone-training crop defect | High | [L] Mouth below the image in 59 of 70 conversation clips; [R] traced to the fixed (48, 48) inverse mapping in [`a24/s8_data.py:53`](../../asr_aug/synvid/a24/s8_data.py#L53) | S8b and every recipe using it | LoRA trained on misframed mouths; S8c fixes it; downstream effect not detected on WER | Keep the old route for reproduction; mark affected manifests; mouth-in-frame check on new data | Compare S8b and S8c on similarity (priority 3) |
| **C7** | Audio-based selection and retry mismatch | High | [V] V7 pool: 149/1,200 dropped; drop rate 7.9 % (1–4 words), 11.0 % (5–7), 15.0 % (8–10), 25.2 % (≥ 11). B70: 205–207 of 210 first attempts pass per recipe; C4 and V7 both pass on the original seed for 204 pairs. C2/C2X pools: 2,016 and 2,006 of 2,400 first attempts pass; both pass for 1,944 pairs | Every pool and gate | Long or hard sentences are under-represented; retained clips are conditioned on rendering clean audio; retries break seed pairing | Evaluate original attempts regardless of the audio result, with the result as a covariate; report yield by length and phonetic content | Stage-count table (requested, generated, audio-verified, crop-valid) per seed in every readout |
| **C8** | Non-significance read as equivalence | High | [V] [`a31/artic.py:97`](../../asr_aug/synvid/a31/artic.py#L97): "matches" = CI includes 0 and |difference| < 10 % of real. §8.1.5 falls back to ±10 % of the real mean when fewer than 20 second takes exist | §7.31.2 C4 "matches"; S2 issue 6; §8.1 | Small or noisy samples produce "matches" | Two one-sided tests (TOST) with a margin from the real-versus-real floor; report "not resolved" otherwise | Power check: the margin must be detectable at the available n |
| **C9** | Reference-frame reuse and session dependence | High | [V] V7 pool: 217 first frames for 1,200 prompts (up to 6 each), all from one session; B70: one session; home: 7 days | Pool statistics; any bootstrap that treats clips as independent | Confidence intervals too narrow; appearance similarity inherited from the template rather than generated | Cluster bootstrap by template and by session or day; compare each generated clip with real clips of other templates for appearance | Report effective sample size and cluster counts |
| C10 | Activity threshold from one 300-clip ApNet sample | Medium | [L] 0.25 × p95 of velocity on 300 gen-train clips, unchanged for generated clips; sensitivity never checked (S2 issue 7) | All timing | Lead, active span and spw depend on an unvalidated constant | Validate the detector against forced alignment (§10.1); sensitivity sweep 0.15–0.35 | Agreement with alignment-derived speech onset and offset on real clips |
| C11 | Landmarks are EMA-smoothed and raw landmarks are not stored | Medium | [V] Stored keys exclude `raw` despite the docstring; recipe `ema_alpha` 0.8 | Spectral analysis; velocity | The causal EMA and the extra three-frame filter both attenuate high frequencies and shift phase; the 1–10 Hz peak frequency is biased downward | Re-run devcrop with smoothing off for analysis (option `--ema`), or correct by the known transfer function; compute spectra without the three-frame filter | Spectrum of a planted 5 Hz and 8 Hz modulation recovered within tolerance |
| C12 | Sharpness tracks face scale | Medium | [L] §7.6 item 4: devcrop Laplacian variance follows the devcrop scale | §7.13 and §7.20 "better" rules, V tables, §8.1 F1 (fixed-scale ROI, which addresses it) | Earlier sharpness verdicts confounded | Fixed-scale ROI only, as §8.1 F1 | Planted blur at fixed scale |

### 6.2 Engineering and reproducibility issues

| ID | Issue | Severity | Evidence | Consequence | Correction [P] | Verification |
|---|---|---|---|---|---|---|
| E1 | Incomplete benchmark acceptance | High | [R] [`a22/b22.py:38`](../../asr_aug/synvid/a22/b22.py#L38) skips missing runs, averages whatever seeds exist, pairs on as few as 10 sentences; a fixture with 10 of 12 rows exited 0 with CI [−1, −1] | Verdicts on partial grids | Explicit expected matrix of recipes, sets, seeds and item IDs; block the verdict when incomplete | Fixtures: missing seed, duplicate ID with the right count |
| E2 | Background crop-worker failures pass silently | High | [R] `gate.sbatch` starts four shards and calls bare `wait` under `set -e`; a shard exiting 17 did not fail the job | Silent data loss; a fold could lose a quarter of its clips and still pass the 720-clip floor | Wait per PID and propagate exit codes; require a success or rejection record per item | Kill a worker in a dummy run; no manifest may be published |
| E3 | Stale settings and reused outputs | High | [R] [`a24/ltx_run.py:33`](../../asr_aug/synvid/a24/ltx_run.py#L33) skips by sentence and seed; `settings.json` written only if absent (line 50); a changed prompt with a zero-byte video gave `todo=0`; audio check and judge cache by ID | Wrong video and old score kept after a change | Hash text, frame, recipe, weights, seed and code; bind scores to hashes; atomic publish; decodability check | Change the prompt or truncate a file: must regenerate or fail |
| E4 | Exclusion list fails open | High | [R] [`a22/x_prep.py:102`](../../asr_aug/synvid/a22/x_prep.py#L102): unmatched globs and unreadable files print a skip and continue | Possible overlap with patient roles on a rebuild (none found in the published pool) | Pin role files, counts and hashes; stop on missing input | Remove one role: build must fail |
| E5 | Text normalisation changes meaning | Medium | [R] [`a22/x_prep.py:83`](../../asr_aug/synvid/a22/x_prep.py#L83) turns "3.5 percent" into "three five percent" | Audio and reference agree on a distorted phrase | Parse whole numeric expressions; reject unsupported forms; version any new corpus | Fixtures for decimals and currency; corpus audit by source |
| E6 | Cross-cluster configuration discrepancies | High | [V] The Torch trainer wrapper [`a24x/code/t.sbatch`](../../asr_aug/synvid/a24x/code/t.sbatch) still has no reference to `XJ`; the BigPurple wrapper adds `--extra-train-jsonl`. [R] [`a24/bp_move.sh`](../../asr_aug/synvid/a24/bp_move.sh) rewrites only item-directory paths and deletes the source without hash comparison | A fallback run silently drops the 296 extra real rows; transferred manifests can point to the wrong cluster | One shared argument builder with a manifest fingerprint; dry-run both launchers and diff arguments; verify copies by hash | Dry-run diff; empty-destination resolution test |
| E7 | Inconsistent scoring and changing criteria | Medium | [R] [`a26/bport_read.py:95`](../../asr_aug/synvid/a26/bport_read.py#L95) lacks the harm branch of [`a24x/code/a24x_read.py:112`](../../asr_aug/synvid/a24x/code/a24x_read.py#L112). [L] W1 evaluated λ 0.05/0.03; gate B amended after the result (§7.28b); [V] [`a22/b22.py:109`](../../asr_aug/synvid/a22/b22.py#L109) ranks with random jitter for Spearman; sharpness kept in rules after it was shown confounded | Labels and rankings depend on the scorer version | One shared verdict function; average ranks; freeze the analysis program and fixtures before submission | Benefit, inconclusive and harm fixtures on both cluster formats |
| E8 | Untracked experiment code and fragile dependencies | Medium | [V] `git status`: `a26/`, `a27/`, `a28/`, `a29/`, `a31/`, `a24x/code/`, `a22/c1o*` untracked; `PLAN.md`, `a22/b22.py` modified; `a24x/l1.py` deleted. Hard-coded paths into another user's scratch ([`a31/d/d_decode.py:36`](../../asr_aug/synvid/a31/d/d_decode.py#L36)); the Whisper cache deletion broke nine gate jobs (§7.31.8c) | A checkout of the commit cannot reproduce the latest results | Commit code (no patient media); list external paths in one file and check them at job start | Fresh checkout dry-run |
| E9 | Re-ranker cache keys | Low | [R] [`a23/a23_chain.py:69`](../../asr_aug/synvid/a23/a23_chain.py#L69) keys by model nickname, not weights or context; writes the shared cache in place | Old scores reused after a model change | Include weight, tokenizer and context digests; atomic per-run writes | Change the context: cache miss expected |

### 6.3 Checklist before any new measurement or experiment

In order. Items 1–6 block the re-evaluation in §11; items 7–10 block new generation.

1. [ ] Inner-lip aperture (points 22/26 or stored `aperture`) in every articulation feature; outer height, width and thickness reported separately (C1).
2. [ ] Edge-safe smoothing and a sustained-activity rule; threshold recomputed; fixture suite passes (C2, C10).
3. [ ] Activity detector validated against forced-alignment speech boundaries on real clips (§10.1).
4. [ ] Overlap audit: no evaluation or reference clip inside any measurement model's training set (C3); ApNet retired from goal-1 scoring.
5. [ ] Per-source and T_all references built; day-fold rule applied to home clips (C4, §3.6).
6. [ ] Stage-count table and expected-matrix completeness check in every readout (E1, C7).
7. [ ] Per-PID worker waits and per-item status records (E2).
8. [ ] Input hashing for generation, audio check and judge; atomic outputs (E3).
9. [ ] Exclusion lists pinned by hash; normalisation fixed in a new corpus version (E4, E5).
10. [ ] Shared launcher argument builder; Torch and BigPurple dry-run diff (E6); experiment code committed (E8).

---

## 7. Statistical audit

### 7.1 Selection bias

- **Benchmark reuse.** heldout30 informed C2/C4 selection after ~40 runs; conf40 then informed the V7 pick and tie-break. B70 is a development set [L]. New, reserved sentences and first frames are needed for any confirmatory comparison.
- **Survivorship through the audio check.** Retained clips are those whose generated audio was transcribed exactly. The longer the sentence, the more likely it is removed (C7) [V]. Conditional similarity on survivors overstates the generator's quality on hard prompts.
- **Retry substitution.** A failed first attempt is replaced by a seed + 1 attempt. Within a "seed 1" run, the retried sentences come from a different random draw than the comparator's clips. Pairing by original seed, ignoring the audio result, restores the design: 210 of 210 original attempts exist for every B70 recipe and 2,400 of 2,400 for C2 and C2X [V].
- **Tie-break on an affected measure.** The V7 pick broke a statistical tie with ApNet speed over the whole clip, which carries both C2 and C3 [V].

### 7.2 Leakage

| Path | Status |
|---|---|
| ApNet training ↔ conf40 real clips | 31/40 [V] (C3) |
| J training ↔ B70 | Text excluded [V]; but J's training clips are inside T_mac, so J features cannot serve a T_mac reference (§8.1 already notes this) |
| S8b LoRA ↔ B70 real | No overlap: heldout30 sentences excluded from gen_train, conf40 is MacBook-only [V] |
| S8b LoRA ↔ T_iph and T_conv | The LoRA was trained on 289 `v34` and 70 `real` clips: generated clips may sit close to those references because of training, not realism; F7 must use held-out takes [V] |
| v3.4 session ↔ first home day | Same date (2026-10-28) [L] |
| First-frame template ↔ appearance | Generated appearance inherits its template; compare against real clips from other templates [P] |

### 7.3 Uncertainty

- Generator seed noise: readability SD 0.09 across seeds on 30 sentences [L]; every single-seed comparison before §7.9 is inside it.
- Home test resolution: 193 clips and seed noise of about 13 errors hide effects under ~10 errors [L]; soup-level SD 6.3 [L].
- The clip bootstrap holds the generated corpus and trained models fixed; it does not describe variation across future days [R].
- Feature-space distances on 69 sentences × 3 seeds need permutation tests and the real-versus-real floor to be interpretable (S2 §3).

### 7.4 Measurement validity

Instruments must be shown to measure the same thing on real and generated clips. Today: ApNet trained on real frames only (S2 issue 3); landmarks from MediaPipe on generated faces untested; sharpness confounded with scale (C12); timing depends on an unvalidated threshold and a padded filter (C2, C10); the three-frame filter's gain is $|H(f)| = |1 + 2\cos(2\pi f/25)|/3$, which is 0.92 at 2 Hz, 0.54 at 5 Hz, 0.21 at 7 Hz, zero at 8.33 Hz and 0.21 (sign-inverted) at 10 Hz [V by calculation]. A peak modulation frequency read from smoothed series is therefore biased toward low frequencies.

### 7.5 Repeated samples and units of analysis

| Comparison | Correct independent unit | Notes |
|---|---|---|
| Paired B70 recipe contrasts | Sentence (3 seeds averaged within sentence) | Also cluster by template session where templates repeat |
| Pool versus real pool | Template (first frame) for synthetic; recording session for real | V7 pool has 217 templates, not 1,051 independent clips |
| Home target | Day (7) for between-day claims; clip within day for within-day claims | Seven days give no power for day-level inference |
| Training replications | Training seed set | Two seed sets of one recipe differ by up to 16 errors [L] |

### 7.6 Misleading conclusions to retire or restate

| Recorded statement | Restated |
|---|---|
| "V7 mouth speed is now near real" (§7.20) | V7's 95th-percentile opening velocity matches; its opening is 1.25–1.36× wider and its pace 1.58× slower (§7.31.2) |
| "C4 matches the patient's mouth opening" (§7.31.2) | No difference was detected with ApNet, which was trained on 31 of the 69 real clips; equivalence was not tested |
| "Trailing silence 0.04–0.3 s against 0.76–0.84 s" (S2 §2.2) | Measured with a zero-padded filter; edge-padded C4 seed 1 shows 0.40 s against 0.76 s |
| "Framing was not the cause" (§7.25) | O failed; R recovered the C1 loss, so crop geometry mattered; size, placement and surround were never isolated |
| "Fine detail does not matter" (§7.13 P2) | It did not matter to the zero-shot judge on generated clips; blur matters to the fine-tuned reader on real clips (§7.31.7a) |
| Stock-versus-J Spearman 0.72 (§7.22.9) | Computed with random tie-breaks on heavily tied per-clip WER (E7) |

### 7.7 Multiplicity

The B-port screened about 13 arms against one reference [L]; the only screen pass did not replicate. §8.1 applies Holm over five contrasts and labels the rest descriptive, which is sound and should be kept in the amendment.

## 8. Literature review

### 8.1 Method

This section combines three bodies of reading. Fable's report (S2 §3) re-read 13 papers in HTML or abstract; its verification log is kept in S2 §6. The two earlier project reviews ([generators, 2026-11-12](lit-review-synvid-generators-2026-11-12.md); [downstream use, 2026-11-28](lit-review-synvid-downstream-2026-11-28.md)) are taken as given. For this consolidation, 12 further searches on 2026-12-12 covered personalised articulation, forgery detection with lip-reading features, conditional distribution metrics, scoring rules, data copying, the natural statistics of audiovisual speech, kernel two-sample tests and human evaluation. The new items were checked at abstract or search-summary level (status in §8.10). This is one reviewer's reading, not a systematic review.

### 8.2 Distribution distances

**Fréchet distance (FID, FVD).** For feature means $\mu$ and covariances $\Sigma$ of real ($r$) and generated ($g$) sets, $d_F^2 = \lVert \mu_r - \mu_g \rVert^2 + \mathrm{Tr}\big(\Sigma_r + \Sigma_g - 2(\Sigma_r \Sigma_g)^{1/2}\big)$. Intuition: the distance between two Gaussians fitted to the features. Limitations: Gaussian assumption, bias that depends on sample size, and for video the I3D features favour per-frame content over motion (Ge et al., arXiv:2404.12391). FVD needed 4,350–4,700 videos to converge (Luo et al., arXiv:2410.05203). **Not applicable** to 69 sentences × 3 seeds.

**Maximum mean discrepancy (MMD).** With a kernel $k$, the unbiased estimate for samples $x_{1..m}$ and $y_{1..n}$ is

$$\widehat{\mathrm{MMD}}^2_u = \frac{1}{m(m-1)}\sum_{i\neq j}k(x_i,x_j) + \frac{1}{n(n-1)}\sum_{i\neq j}k(y_i,y_j) - \frac{2}{mn}\sum_{i,j}k(x_i,y_j)$$

(Gretton et al., JMLR 2012). Intuition: the difference between the average similarity within each set and across the sets; zero in expectation when the distributions are equal (for a characteristic kernel). Variants: the Kernel Inception Distance uses a cubic polynomial kernel (Bińkowski et al., arXiv:1801.01401); CMMD uses CLIP features with an RBF kernel (arXiv:2401.09603); JEDi uses V-JEPA features with a polynomial kernel and converged with 700–800 videos (arXiv:2410.05203). Limitations: the value depends on kernel and bandwidth, has no natural unit, and needs a permutation test. **Applicable** for joint feature distributions.

**Energy distance.** $\mathcal{E}(X,Y) = 2\,\mathbb{E}\lVert X-Y\rVert - \mathbb{E}\lVert X-X'\rVert - \mathbb{E}\lVert Y-Y'\rVert$ (Székely and Rizzo). It equals an MMD with a distance-induced kernel and needs no bandwidth. **Applicable**, also as the basis of the conditional energy score (§8.5).

**One-dimensional Wasserstein-1.** $W_1(F,G) = \int_0^1 \lvert F^{-1}(u) - G^{-1}(u)\rvert\,du$: the average horizontal gap between the two quantile functions, in the feature's own units. Ramdas, García Trillos and Cuturi (arXiv:1509.02237) connect it to QQ plots, Kolmogorov–Smirnov, energy and kernel tests. **Applicable** to every scalar feature; the most interpretable choice.

**Classifier two-sample test (C2ST).** Train a classifier to separate real from generated; held-out accuracy or AUC near 0.5 means the classifier cannot tell them apart (Lopez-Paz and Oquab, arXiv:1610.06545). Limitation: one trivial artefact (codec, soft first frames) can drive the AUC to 1.0 for every recipe, and the AUC then carries no ranking information. LipForensics (Haliassos et al., arXiv:2012.07657) showed that frozen lip-reading features detect manipulated mouths and generalise across manipulation types, which makes saturation in lip-reader space likely here. **Diagnostic only.**

**Fidelity and diversity.** Improved precision and recall (Kynkäänniemi et al., arXiv:1904.06991) estimate the share of generated samples inside the real manifold and vice versa via $k$-nearest-neighbour balls; density and coverage fix their sensitivity to outliers (Naeem et al., arXiv:2002.09797); α-precision, β-recall and authenticity add a copying test (Alaa et al., arXiv:2102.08921). **Applicable** as a diagnostic in a fixed embedding.

**Data copying.** Meehan, Chaudhuri and Dasgupta (arXiv:2004.05675) compare distances from generated samples to the training set with distances from a held-out real sample to the training set, cell by cell; a generator that copies sits closer to its training data than held-out real data does. Bhattacharjee et al. (arXiv:2302.13181) show the test mostly catches global copying and propose a point-wise version. **Applicable** to the LoRA training clips (F7).

### 8.3 Talking-head and lip-specific evaluation

- **SyncNet LSE-C / LSE-D** (from Wav2Lip, arXiv:2008.10010) measure audio–lip synchrony. Yaman et al. (arXiv:2405.04327) show they are unstable under affine shifts and propose AV-HuBERT-based metrics, one of them visual-only: generated lips against ground-truth lips, no audio. The visual-only variant is a sentence-conditional articulation measure that does not use WER (§9.6).
- **THEval** (arXiv:2511.04520): eight metrics in three groups, including lip dynamics from pairwise distances of 40 lip landmarks over time and silent-lip stability; Spearman 0.870 with human ratings.
- **PVSync** (arXiv:2610.09223, abstract): timing offset and phoneme-level articulation; rank agreement with humans 0.83 against 0.34 for LSE-C.
- **FVMD** (arXiv:2407.16124): keypoint velocity and acceleration histograms compared by Fréchet distance; Pearson 0.85 with humans against 0.67 for FVD on its set.
- **AUE-L** (arXiv:2506.22044): lower-face action-unit error for the similarity of individual talking motions.

### 8.4 Personalised articulation

- **Lip2Wav** (Prajwal et al., arXiv:2005.08209, CVPR 2020) argues that accurate lip-to-speech mapping is speaker-specific and learns it from about 120 hours per speaker. semg3 has about 1,400 clips, so person-specific modelling must start from a pretrained prior.
- **Imitator** (Thambiraja et al., arXiv:2301.00023, ICCV 2023) learns a speaker's style from a short reference video on top of a style-agnostic prior, and adds a lip-contact loss on detected bilabial consonants (/m/, /b/, /p/) to make closures plausible. Two ideas transfer: a bilabial closure rate is a measurable articulation event for semg3 (§9.3), and style adaptation on a pretrained prior matches the project's pretrained-only rule.
- **StyleTalk** (Ma et al., arXiv:2301.01081, AAAI 2023) extracts a style code from a reference video's facial motion and conditions the decoder on it.
- **Dysarthric zero-shot cloning** with F5-TTS shows a bias toward intelligibility over speaker and prosody preservation (arXiv:2508.05102). V7's wider-than-patient mouth is the visual analogue.

### 8.5 Conditional evaluation and scoring rules

- **Conditional Fréchet distance.** Soloveitchik et al. (arXiv:2103.11521) define a conditional Wasserstein distance and a closed-form conditional FID for the Gaussian case: the distance between generated and real distributions given the same condition. It formalises why sentence-conditional evaluation differs from marginal evaluation.
- **Energy score.** For a predictive distribution $P$ and outcome $y$, $\mathrm{ES}(P,y) = \mathbb{E}\lVert X - y\rVert^\beta - \tfrac{1}{2}\mathbb{E}\lVert X - X'\rVert^\beta$ with $\beta \in (0,2)$ is a strictly proper scoring rule (Gneiting and Raftery, JASA 2007): in expectation it is minimised only when $P$ equals the true distribution of $y$. Pacchiardi et al. (arXiv:2112.08217, JMLR 2024) use it to train and evaluate generative networks; for one dimension and $\beta = 1$ it reduces to the CRPS. Here $P$ is the generator's distribution for one sentence and $y$ is the patient's real take of that sentence (§9.3).

### 8.6 Natural statistics of audiovisual speech

Chandrasekaran et al. (PLoS Computational Biology 2009) found that mouth-opening area and the acoustic envelope are both modulated at 2–7 Hz, the syllable rate, and that mouth movement leads voice onset by 100–300 ms. Two consequences: the 1–10 Hz modulation spectrum of the inner aperture is a principled articulation feature, provided the smoothing does not distort it (§7.4); and a visual lead before audio onset is normal, so audio onset belongs in a separate audiovisual diagnostic. semg3 is post-laryngectomy with a weak voice, so audio–visual coupling may be atypical; visual-only features are the primary basis.

### 8.7 Statistical methods

- **Equivalence testing.** Two one-sided tests (TOST; Schuirmann 1987; Lakens 2017) declare equivalence when the confidence interval of the difference lies inside a pre-specified margin $(-\delta, +\delta)$. Absence of a significant difference is not evidence of equivalence.
- **Permutation tests** give exact null distributions for MMD and energy statistics at small $n$.
- **Cluster and hierarchical bootstrap** (Field and Welsh, JRSS-B 2007) resample at the level of the independent unit (template, session, day) and then within it.
- **Holm correction** for a small set of tested contrasts, as §8.1 already specifies.

### 8.8 Human evaluation

HYPE (Zhou et al., arXiv:1904.01121, NeurIPS 2019) measures the human deception rate in real-versus-generated judgements, with a time-limited and an unlimited variant, and found automated metrics to be noisy proxies. TalkLip (arXiv:2303.17480) evaluated intelligibility with two lip readers. A blinded two-alternative forced choice on matched pairs is the simplest valid design for semg3 (§10.5).

### 8.9 Synthetic data and downstream use

SynthVSR (arXiv:2303.17200) showed transfer from synthetic lip video in a large multi-speaker setting. FID correlates at 0.16 with downstream accuracy (arXiv:1905.10887). For TTS data, a medium band of a real-versus-synthetic classifier score selected the best subset (arXiv:2306.00998). Synt++ (arXiv:2110.11479) used separate real and synthetic normalisation statistics; the project's "double BN" variant is a different implementation and its null result applies only to that variant [L].

### 8.10 Applicability to semg3

| Method | Gives | Main limitation | semg3 use | Status of citation |
|---|---|---|---|---|
| 1-D Wasserstein per feature | Interpretable gap in feature units | Ignores dependence between features | Primary, every scalar feature | Ramdas et al.: search summary |
| MMD / energy distance | Joint distribution gap | Unitless; kernel choice | Primary, per factor | Gretton 2012, Székely–Rizzo: standard references; KID: search summary |
| Conditional energy score | Sentence-specific fidelity with spread | Needs a fixed-length, time-normalised representation; noisy with 3 seeds | Primary conditional measure | Gneiting–Raftery: standard; Pacchiardi: search summary |
| Paired DTW and event agreement | Trajectory and closure correspondence | DTW is not a metric; alignment can hide timing errors | Conditional articulation | Standard method |
| C2ST AUC | Detectability | Saturates on one artefact | Diagnostic | Lopez-Paz: abstract (S2); LipForensics: search summary |
| Density / coverage, α/β | Fidelity versus diversity | Embedding-dependent | Diagnostic | Re-read in S2 |
| Data-copying test | Memorisation | Needs held-out real takes | Diagnostic (F7) | Meehan: search summary |
| FVD | — | Sample size, content bias | Not used | Re-read in S2 |
| Human 2AFC | Ground truth for perceived realism | Cost; rater access to patient video | Validation | HYPE: search summary |

**What the literature does not give.** No paper found measures speaker-specific lip-motion similarity for one patient, and none validates a distribution metric on 96×96 grey mouth crops (S2 §3). The articulation factor is the project's own construction and must pass §10 before use.

---

## 9. Similarity framework

### 9.1 Reconciling the two reviews

Fable's pre-registration (S3) and the independent review (S4) agree on the goal and most methods. They differ on twelve points. Each is resolved below; the resolution feeds amendment §8.1b (adopted 2026-12-12; Appendix C).

| Topic | Fable's §8.1 | Combined recommendation | Reason |
|---|---|---|---|
| Target distribution | T_mac primary, T_home secondary | T_all in observed proportions, plus every source separately | B70 and T_mac cover 50 % of the patient's recordings; home is 13.6 % and the downstream target (§3). Day-fold rule protects home |
| Main quality measure | C2ST AUC in frozen stock USR space | Appearance, articulation and timing distances are primary; AUC diagnostic | §8.1.6 itself expects the headline to saturate (P ~70 %); LipForensics predicts saturation in lip-reader space; an AUC cannot say which property is wrong |
| Mouth opening | Points 11 and 17 | Inner points 22 and 26, or the stored `aperture` | Verified layout: 11/17 are the outer midline (C1) |
| Timing | `pace13.py` definitions with threshold sensitivity | Fix the edge artefact and validate the activity detector first | Zero padding moves C4's tail from 0.40 s to 0.04 s (C2); sensitivity sweeps of a biased detector stay biased |
| Motion frequency | Peak frequency 1–10 Hz after 3-frame smoothing | Compute the spectrum without the extra smoothing and correct for the EMA | The 3-frame filter has a null at 8.33 Hz and gain 0.54 at 5 Hz (§7.4); landmarks are already EMA-smoothed (C11) |
| Classifier performance | Headline ranking criterion | Diagnostic, validated against planted defects and humans | Same as main measure |
| Camera realism | F6 can affect the overall ranking | Separate supporting assessment | Camera motion is a capture property; H1 can transfer it post hoc; it should not decide which generator articulates like the patient |
| Audio onset | Part of F3 timing | Separate audiovisual diagnostic | Mouth normally leads voice by 100–300 ms (§8.6); the patient's voice is weak; audio onset measures the soundtrack, not the video |
| Historical generator ranking | Descriptive comparison only | Keep that correction | The known order came from J WER |
| WER | Side column, Spearman against J WER reported | Excluded from every quality decision, including tie-breaks | The user's 2026-12-11 instruction; the V7 tie-break shows how WER-adjacent rules leak back |
| Human evaluation | Deferred | Recommended to validate the automated measures | No automated measure has been validated on semg3 crops |
| New generation | Outside the registered experiment | A future experiment after the existing videos are evaluated | Unchanged in substance; made explicit in the roadmap (§13) |

### 9.2 Notation

- Real reference sets $T_k$ for sources $k \in \{\text{mac}, \text{iph}, \text{conv}, \text{home}\}$, with observed weights $w_k$ (§3.2); pooled $T_{\text{all}}$ samples each source at its weight.
- Generated set $X_r$ for recipe $r$; sentence $s$; seeds $j = 1..m$ ($m = 3$ on B70).
- Feature map $\phi_f$ for feature $f$; a factor $F$ is a set of features.
- Floor $d_0$: distance between disjoint real halves of matched size; far anchor $d_{\text{far}}$: distance of the two-stage zero-shot set (zs2) to the reference.

### 9.3 Measurements

#### Primary factors

| Factor | Features (per clip) | Notes |
|---|---|---|
| **A. Mouth appearance** | Fixed-scale mouth-ROI brightness, RMS contrast, Laplacian variance at fixed scale, mouth width in source pixels; stage 2: DINOv2 mouth-crop embedding | Compare generated clips with real clips from other templates to avoid crediting the first frame |
| **B. Articulation** | Inner aperture $a(t)$ = points 22–26 over width 8–14; width $w(t)$ relative to a face-scale reference; outer height (11–17) and lip thickness reported separately; inside speech: amplitude (p5, p95, range), velocity and acceleration distributions, amplitude-normalised velocity $\dot a / \mathrm{range}(a)$; bilabial closure rate (share of /p b m/ intervals with $a < \varepsilon$); viseme-conditioned mean shape $(a, w)$ at viseme centres from forced alignments ([`align_words.py`](../../asr_aug/synvid/align_words.py), [`t2m2/align_npz.py`](../../asr_aug/synvid/t2m2/align_npz.py)); modulation spectrum of $a(t)$ 1–10 Hz (Welch, unsmoothed or EMA-corrected), 2–7 Hz band share and spectral centroid | Face-scale reference from the non-mouth points of the 28-point layout, to be confirmed against the layout [P] |
| **C. Timing** | Visual lead (first sustained activity), active span, trailing stillness, seconds per word, word-duration and pause distributions where alignments exist, clip length per word | Requires the corrected detector (C2, C10) and the validation in §10.1 |

#### Diagnostics (reported, not ranked)

| Factor | Features | Distance |
|---|---|---|
| D. Reader space | Frozen stock USR 2.0 encoder, mean over frames, L2-normalised; a second family (AV-HuBERT visual) to reduce single-family bias | C2ST AUC (PCA fitted on the reference, folds grouped by sentence), MMD², density and coverage |
| E. Generic video | V-JEPA or VideoMAE-v2 features of the mouth-crop video (stage 2) | MMD² in JEDi form |
| H. Copying | Nearest-neighbour distance to LoRA training clips against held-out real takes | Meehan three-sample statistic; share closer than real–real median |

#### Supporting assessments (separate)

| Assessment | Features | Reference |
|---|---|---|
| F. Camera and capture | Jitter, drift, roll SD, yaw, mouth/frame, mouth px ([`a31/handheld.py`](../../asr_aug/synvid/a31/handheld.py)) | T_home by fold; per source |
| G. Audiovisual onset | Audio onset and offset of the generated soundtrack, visual lead, lag = visual − audio onset | Real clips' own lag distribution |

### 9.4 Distances and formulas

**Per-feature distance.** $D_f(X,T) = W_1(\hat F^X_f, \hat F^T_f) / \hat\sigma^T_f$, the Wasserstein-1 distance in units of the reference standard deviation. A factor's marginal distance is the mean of its features' $D_f$; each feature is also reported.

**Joint distance.** $\widehat{\mathrm{MMD}}^2_u$ on the standardised feature vector of each factor, RBF kernel with the median-heuristic bandwidth on $T$, plus the energy distance as a bandwidth-free check. Significance by permutation (10,000 permutations, clustered by template or session).

**Conditional energy score (sentence-specific).** For sentence $s$ with real take $y_s$ and generated takes $x_{s1}, \dots, x_{sm}$, and a fixed-length, time-normalised representation $\psi$ (for example $a(t)$ resampled onto word-aligned time, or a frozen-encoder embedding):

$$\mathrm{ES}_s = \frac{1}{m}\sum_{j=1}^{m}\lVert\psi(x_{sj}) - \psi(y_s)\rVert - \frac{1}{2m(m-1)}\sum_{j\neq l}\lVert\psi(x_{sj}) - \psi(x_{sl})\rVert, \qquad \overline{\mathrm{ES}} = \frac{1}{S}\sum_s \mathrm{ES}_s$$

The first term rewards closeness to what the patient did; the second rewards the right amount of spread across seeds. The score is proper: in expectation, no generator beats one whose distribution for that sentence equals the patient's. Calibrate with real second takes where they exist ($\psi$ of take 1 scored against take 2); the count of B70 sentences with a second take is a step-0 item; second takes in the generator pool are few and often cross-session.

**Paired trajectory distance.** $\mathrm{DTW}(a_x, a_y)/L$ along the optimal path of length $L$, relative to the same quantity for real second takes. DTW absorbs timing differences, so it is read together with factor C, never alone.

**Event agreement.** Precision and recall of detected closures against bilabial positions predicted from the text (with the alignment's timing for real clips and a visual alignment for generated clips).

**Scaling to a common unit.** For each factor and recipe, the gap position

$$p(X) = \frac{d(X) - d_0}{d_{\text{far}} - d_0}$$

is 0 at the real floor and 1 at the two-stage zero-shot anchor (§8.1.3). The TTSDS2-form score $S(X) = 100\, d(X,A)/\big(d(X,T) + d(X,A)\big)$, with $A$ the anchor set, is reported alongside: 100 means indistinguishable from real, 50 means as close to the anchor as to real. Confidence intervals by a 10,000-draw bootstrap over the independent unit (§7.5), resampling $X$, the floor set and the anchor together.

### 9.5 Reference distributions and floors

| Floor | Construction | What it measures |
|---|---|---|
| Split-half | 200 random disjoint halves of a reference at the recipe's $n$, sentence-disjoint | Sampling noise of the measurement |
| Session | `s3` against `s3ov` (both MacBook) | Shift between two recording days on one device |
| Device | MacBook against iPhone read speech | Device effect, to be kept out of the generator gap |
| Day | Home fold 1 against fold 2 | Day-to-day variation in real use |
| Second take | Same text, two real takes | The conditional floor for the energy score and DTW |
| Far anchor | zs2 against the reference | The upper end of the scale |

A recipe is at the floor on a factor when its distance lies inside the 95 % range of the split-half floor. Session and day floors show how large a shift real recordings themselves produce; a generator gap smaller than the session floor is not practically meaningful.

### 9.6 Why matching aggregate distributions cannot guarantee sentence-specific articulation

Marginal and joint distances compare pools of clips. They are blind to which clip goes with which sentence. Four constructions show what they miss.

1. **The retrieval generator.** A "generator" that returns a random real clip of a different sentence matches every marginal distribution exactly, at the floor on every factor, while its articulation is wrong for every sentence. Only a conditional measure (energy score, paired DTW, event agreement, or a visual-only comparison with the real lips of the same sentence) detects it.
2. **Frame shuffling.** Shuffling frames within a clip keeps the distribution of per-frame appearance and aperture values. Velocity, spectra and timing change, but a per-frame feature such as aperture p95 does not move at all.
3. **Compensating mixtures.** A recipe that produces half its clips with too wide a mouth and half too narrow can match the pooled aperture distribution while no individual clip is patient-like. Per-sentence spread (the energy score's second term) and per-clip features expose it.
4. **Text composition.** Synthetic pools use public conversational text; the references contain the patient's prompts. Differences in viseme composition move aggregate articulation distributions even for a perfect generator. Viseme-conditioned features, or re-weighting by viseme composition, separate text effects from generator effects. The floor carries the same text difference only when the floor set shares the recipe's sentences (R0 on B70).

Conditional measures add sentence specificity but bring their own limits: one real take per sentence makes the conditional floor noisy; alignment of generated clips is uncertain because the mouth leads the generated voice by 0.2–0.5 s [L]; and DTW can hide timing errors. Readability (judge WER) is sentence-conditional too, but it is excluded by the objective and was the selection criterion historically. The visual-only lip-feature comparison of Yaman et al. (§8.3) is the closest non-WER substitute and is recommended as a diagnostic. The framework therefore requires a recipe to pass both the marginal factors and the conditional articulation measure.

### 9.7 When each measure misleads

| Measure | Misleading when | Guard |
|---|---|---|
| Per-feature $W_1$ | Features are correlated or the instrument is biased on generated frames | Joint MMD; instrument validation on generated frames |
| MMD² | Bandwidth too wide or too narrow; small $n$ | Median heuristic fixed on $T$; permutation test; energy distance check |
| Energy score | $\psi$ is insensitive or misaligned; the patient's real variability is large | Validate $\psi$ with sentence-swap controls (§10.2); second-take floor |
| DTW | Large timing errors are absorbed | Read with factor C |
| C2ST AUC | One artefact saturates it; reader family shared with the selection judge | Diagnostic only; second family; planted defects |
| Density / coverage | Embedding not tuned to mouths | Use within D only |
| Copying test | Held-out real takes absent | Use v3.4 val43 and test57 takes not in the LoRA set |
| Camera features | Head motion and camera motion confounded | Supporting assessment only |
| Gap position $p$ | $d_{\text{far}} - d_0$ small, so $p$ explodes | Separation check (§10.3) |

### 9.8 Proposed decision rule

For a target $T$, recipe $X$ is **closer to real than** recipe $Y$ when (i) on every valid primary factor (A, B, C) $p(X) \le p(Y)$, with at least one difference whose CI excludes zero, and no primary factor where $Y$ is better with CI excluding zero; and (ii) $X$ is non-inferior to $Y$ on the conditional articulation measure (TOST against a margin from the second-take floor, or the weaker split-half margin, labelled as such). Disagreement between factors gives "mixed", reported per factor, no winner. Diagnostics and supporting assessments are reported beside the decision and do not enter it. WER does not enter it.

---

## 10. Metric validation

### 10.1 Instrument validation

| Instrument | Test | Pass criterion [P] |
|---|---|---|
| Inner-lip landmarks on real and generated frames | Manual annotation of inner-lip opening and mouth width on ~200 frames (100 real across sources, 100 generated across recipes), blinded to source | Intraclass correlation ≥ 0.8 on both groups; mean bias within ±0.02 mouth widths; failure (missing face) rate reported by recipe |
| Activity detector | Compare detected speech onset and offset with forced-alignment word boundaries on real clips (`t2m2/align/video_align.jsonl` holds video-frame alignments) | Median absolute error ≤ 3 frames (0.12 s) at both ends, no systematic sign; the same on a hand-checked sample of generated clips |
| Spectral pipeline | Planted 3, 5 and 8 Hz modulations in synthetic traces, passed through the EMA and the analysis | Peak frequency recovered within 0.5 Hz |
| ApNet (only if kept) | Agreement with inner landmarks on clips outside its training set, separately for real and generated | Correlation and bias reported; not used for ranking unless agreement is equal for both groups |
| Reader-space embedding | Planted defects (below) | Responds to blur and stutter; not to the crf-12 round trip |

### 10.2 Controlled distortions

Applied to real clips (truth known), each at a weak and a strong level.

| Distortion | Implementation | Must respond | Must not respond | Pass |
|---|---|---|---|---|
| Retime ×1.2, ×1.46 | `a24/s3.py` rule | C (spw, span), B velocity | A | Strong level outside split-half 95 % range; weak level between floor and strong |
| Lead padding +0.5 s, tail trim to 0.1 s | Insert still frames / cut | C (lead, tail) | A, B amplitude | As above |
| Aperture amplitude ×1.25 | Feature level on $a(t)$; video level by vertical warp of the mouth region | B amplitude | C | As above |
| Mouth blur σ 1 and 3; low-pass σ 2 | `a31/d/d_decode.py` views | A, D | C | As above |
| Stutter 5 Hz | Frame repeats | B velocity and spectrum, D | A | As above |
| Contrast ×0.75, brightness +24 | Photometric | A | B, C | As above |
| crf-12 mp4 round trip | Re-encode | Nothing | All | Inside split-half range everywhere |
| Frame shuffle inside speech | Permute active-span frames | B velocity, spectrum, conditional measures | Per-frame aperture distribution | Demonstrates §9.6 item 2 |
| Sentence swap | Pair each real clip with another sentence's real clip | Conditional measures | All marginal factors | Demonstrates §9.6 item 1 |
| Camera motion | H1 warp on real MacBook clips | F | A, B, C beyond floor | Supporting-assessment check |
| Audio shift ±0.3 s | Shift soundtrack | G | A–F | Diagnostic check |

A factor that fails is dropped or repaired; a repair is written as an amendment before re-running.

### 10.3 Real-versus-real calibration

1. **Floor:** $d_0 = d(R0, T)$ lies inside the central 95 % of 200 split-half distances at $n = |R0|$ (kept from §8.1.4).
2. **Separation:** the CI of $d_{\text{far}} - d_0$ lies above zero; otherwise the factor cannot rank recipes.
3. **Session and device floors** reported for every factor, so a generator gap can be compared with the shift between two real recording days.

### 10.4 Equivalence testing

Paired features use TOST. The margin $\delta$ is the central 90 % of real second-take differences when at least 20 sentences have a second take (kept from §8.1.5); otherwise the 95th percentile of split-half differences, labelled as the weaker margin. Before reading any result, report the smallest margin detectable with 80 % power at the available $n$; if it exceeds $\delta$, the verdict is "not resolved".

### 10.5 Human validation

- **Design.** Blinded two-alternative forced choice: a real clip and a generated clip of the same sentence, side by side in random order, "which is the patient's real recording?". A second task rates whether the mouth movements fit the sentence (5-point scale). 96×96 crops as the reader sees them and 256-pixel mouth views.
- **Sample.** 40 sentences × 3 recipes (for example C4, V7 and the best candidate from §11) × 3 raters = 360 judgements; a deception rate is then estimated within about ±0.05. Real-versus-real pairs (second takes) as an attention and floor check.
- **Validation criterion.** Per clip, the automated factor score predicts human detection with AUC ≥ 0.65; per recipe, the order of automated and human results is reported (descriptive with few recipes).
- **Constraints.** Patient video stays on Torch; viewing through a cluster-side page or a supervised session; raters limited to the project team; the protocol needs the user's approval before it runs.

---

## 11. Existing experiment re-evaluation

### 11.1 Artifacts available on Torch [V]

| Artifact | Count verified 2026-12-12 | Location |
|---|---|---|
| B70 generated recipes | 11 recipes × 3 seeds; 210 original-seed attempts recorded per recipe; 203–207 pass the audio check on the original seed | `a22/b/runs.tsv` and run directories |
| B70 real clips | 70 (heldout30 30, conf40 40) | `t2m2/g4/real_a`, `a24/conf/g4/real_a` |
| C4 versus V7 seed-matched pairs | 210 original attempts per recipe; 204 pairs where both pass on the original seed | `a24/c/c4_s*`, `a24/v/v7_s*`, `a24/conf/*` |
| Auto-duration and end guidance (heldout30) | V5, es06, es10 and C4: 90 original attempts each (3 seeds × 30); K3 one seed | `a24/v/v5_s*`, `a24/v/es06_s*`, `a24/v/es10_s*`, `a24/k/k3` |
| C2 (S8b LoRA, home frames) | 2,400 original attempts; 2,016 pass on seed 1, 70 on retry; 2,074 clips in the pools (1,031 + 1,043) | `a27/x/gen_F*_c*`, `a25/man/x1200_v7h{1,2}.jsonl` |
| C2X (S8c LoRA, same frames) | 2,400 original attempts; 2,006 pass on seed 1, 78 on retry; 2,082 clips in the pools | `a31/c2x/x/gen_F*_c*`, `a25/man/x1200_v7x{1,2}.jsonl` |
| C2 versus C2X matched pairs | 2,400 matched original attempts with files on disk; 1,944 where both pass on seed 1. The review's 2,388 [C] was not reproduced; it may count pairs with a valid crop on both sides, to be settled at step 0 | — |
| hh (C2 with home camera motion) | 2,049 clips (1,012 + 1,037) | `a25/man/x1200_v7h{1,2}_hh.jsonl` |
| V7 MacBook-frame pool | 1,200 prompts, 1,051 kept, 149 dropped by the audio check | `a22/x/gen_v7_c*`, `a25/man/x1200_v7.jsonl` |
| LoRA training clips | 359 (S8b) with render records and alignments; S8c re-cut of the same 359 | `a24/s8/dataset_iphone.jsonl`, `a21/lora/render_*.jsonl`, `a24/s8/render_*.jsonl` |
| Real references | 1,365 take IDs in the split manifests; devcrop npz for all pool and split clips | `a29/split/roles`, `t2m2/crops/npz`, `a25/crops/npz` |

Crops exist only for attempts that passed the audio check. Evaluating original attempts regardless of the audio result needs devcrop for 3–7 original attempts per B70 recipe (210 minus 203–207 first-seed passes) and about 780 C2/C2X seed-1 failures (384 + 394) from their raw videos.

### 11.2 Comparisons

| Priority | Question | Data | Design and controls | Independent unit | Primary measures | Acceptance |
|---|---|---|---|---|---|---|
| **1** | Are the instruments valid? | Real landmarks (all eligible sources), synthetic landmarks (B70, pools) | §10.1–§10.3 | Clip within source; template for synthetic | Instrument agreement, planted-defect response, floors | Every primary factor passes §10 or is dropped |
| **2** | Calm (C4) or exaggerated (V7) articulation prompt: which is closer to the patient? | 210 original seed-matched pairs on B70; real R0 by device | Paired by sentence and seed; audio result as covariate; same first frame and LoRA | Sentence | B articulation (inner aperture amplitude, normalised velocity, closure rate, spectrum), C timing, conditional energy score | §9.8 rule; Holm over the tested contrasts. §8.1.6 expectation (C4 closer on F2) stated in advance |
| **3** | Do corrected LoRA training crops (S8c) bring generated video closer to real? | 2,400 matched original attempts C2 (S8b) against C2X (S8c); B70 G1 2×2 (c4, s8c, c4x, s8cx) | Same item, first frame and seed; only the LoRA differs | First frame (template) and day fold | A, B, C against T_home by fold and T_all | §9.8; template-clustered bootstrap |
| **4** | Do automatic duration (V5) or end guidance (es06, es10) fix timing without losing articulation? | 90 original attempts per configuration (heldout30) + C4 and zs2 | Paired by sentence and seed against C4 | Sentence | C timing (primary), B non-inferiority | Timing gap position reduced with CI excluding zero; articulation non-inferior by TOST |
| **5** | How much does training preparation distort the LoRA's data? | 359 LoRA clips, source recordings and metadata | LoRA clip against its own source, feature by feature | Clip, clustered by session | Post-speech stillness, framing (mouth position, scale), device | Descriptive; quantifies C5 and C6 and predicts what the generator learned |
| **6** | Does post-hoc camera-motion transfer make clips closer to home video? | 2,074 C2 clips and 2,049 hh clips (same IDs) | Same generated content; only motion differs; check the 25 lost clips for selection | First frame and day fold | F camera (supporting); A, B, C must not move beyond the floor | F closer to T_home with CI excluding zero; primary factors unchanged |
| **7** | Does the audio check bias the retained distribution? | Original attempts, retries and rejection records (V7 pool 1,200; C2/C2X 2,400 each; B70) | Accepted against rejected original attempts; drop rate by length, phonetic content and template | Template | A, B, C of rejected against accepted; yield curves | Descriptive; if rejected clips differ, pool-level distances are reported with and without conditioning |
| 8 | Controlled generation pilot | Future | §13 | — | — | — |
| 9 | Personalised motion-conditioned generation | Longer-term research | §12.2 | — | — | — |

### 11.3 Analysis sequence

```mermaid
flowchart TD
  P0[Step 0 inventory and checklist items 1-6] --> P1[1 Instrument validation and floors]
  P1 --> P2[2 C4 vs V7]
  P1 --> P3[3 S8b vs S8c]
  P1 --> P4[4 V5 / endsil timing]
  P0 --> P5[5 LoRA preparation distortion]
  P1 --> P6[6 Camera transfer]
  P1 --> P7[7 Audio-filter bias]
  P2 --> R[Similarity profile of existing recipes]
  P3 --> R
  P4 --> R
  P5 --> R
  P6 --> R
  P7 --> R
  H[Human validation] --> R
  R --> G{User decision}
  G --> P8[8 Controlled generation pilot]
  P8 --> P9[9 Personalised motion conditioning]
```

Priority 5 needs no instrument beyond landmarks and alignments, so it can run in parallel with priority 1.

---

## 12. New research directions

### 12.1 Generator improvements

1. **Re-cut the LoRA data ("S8d") [P].** Keep each clip's natural silent tail (or sample tails from the real distribution) and use S8c's corrected framing. This removes C5 and C6 together. The test is whether generated trailing stillness and lead move toward the floor without articulation loss [H].
2. **Timing at the source.** DurationHead with the LoRA (V5) and a weaker or later end guide (strength around 0.3, or a speech end placed at the real seconds-per-word) were closed on readability; under the new objective they are first candidates, after re-measurement in priority 4.
3. **Device conditioning.** A device token or separate LoRAs instead of dropping MacBook clips; the S8a result (mixed devices cancelled the gain) suggests the model needs to know the device.
4. **Resolution on the mouth.** Synthetic mouths are 96–160 px against 238 px at home because LTX renders 768-px frames [L]. Mouth-centred generation or a tighter first-frame crop raises mouth pixels; factor A will show whether it matters.
5. **First-frame softness.** LTX frame 0 is less sharp than its template frame (ROI Laplacian 38 against 52) and the first 10 % of frames stays soft (34 against 83 for the whole clip) [L]; lossless first-frame input (K6) is cheap to retest under factor A.

### 12.2 Personalised motion conditioning

The patient's 1,414 recordings contain thousands of word and viseme instances. Three routes use them while keeping to pretrained generators.

1. **Articulation bank and retrieval [H].** Extract inner aperture, width and timing per viseme and word from forced alignments of real clips. For new text, assemble a target trajectory from the patient's own instances (unit selection with smoothing at the joins), then drive generation with it, for example through LTX keyframe or landmark guidance. The K7 test (open-mouth keyframes) showed guidance changes mouth speed [L].
2. **Style adaptation [H].** Learn a patient style representation on top of a pretrained motion prior, in the manner of Imitator and StyleTalk (§8.4), including a closure term for bilabials. The LoRA already moves mouth motion toward the patient (S8); a style term would target amplitude and pace explicitly.
3. **Audio-driven generation with the patient LoRA [H].** Audio-driven LTX was only tested zero-shot, before any LoRA existed (0.753, killed) [L]. With TTS timed to the patient's pace, audio conditioning could fix timing; the patient's weak, post-laryngectomy voice means the timing target must come from video, not from the patient's audio.

Risks: copying the bank (check factor H), atypical audio–visual coupling, and alignment errors in generated clips. Evaluation uses the conditional measures of §9.3, because a retrieval approach can match marginals by construction (§9.6 item 1).

### 12.3 Distribution-aware training and selection

1. **Selection and weighting.** A calibrated real-versus-synthetic classifier gives a density-ratio estimate $\hat w(x) = \hat p(x)/(1-\hat p(x))$; clips can be filtered (the medium band of arXiv:2306.00998) or weighted. Any selection changes the distribution and must be evaluated on held-out references.
2. **Checkpoint and strength by similarity.** Choose the LoRA step and strength on the similarity profile of a development split, never on WER.
3. **Distribution-matching objective.** An MMD or energy loss on landmark features of decoded samples during LoRA training. Costly and later.
4. **Coverage-aware text.** Choose prompts to cover the patient's viseme and length distribution, including long sentences that the audio check removes today.

### 12.4 Not recommended now

From-scratch generators (ruled out 2026-11-22); new WER arms before a recipe passes the similarity criteria; another outpainting sweep; 50–70 % share runs.

---

## 13. Experimental roadmap

### 13.1 Phases

| Phase | Content | Depends on | Compute estimate | People time | Success criterion | Stopping rule | Approval |
|---|---|---|---|---|---|---|---|
| A. Instruments | Checklist items 1–6; step-0 inventory; instrument validation; floors; planted defects (priority 1) | §8.1b adopted 2026-12-12 | CPU 3–5 h; reader-space features 1–2 GPU-h (only if D is computed) | ~1–2 days engineering; ~2 h annotation | Every primary factor passes §10 | A factor failing twice after repair is dropped; if B or C fail, no ranking is published | User go-ahead to write `asr_aug/synvid/a32/` and submit |
| B. Re-evaluation | Priorities 2–7 on existing clips | A | CPU ~6 h; devcrop of ~790 original attempts ~1 GPU-h or ~4 CPU-h sharded | ~2 days analysis | Similarity profile per recipe and target; list of decisions that change | Results are findings; no generation follows automatically | Covered by A's go-ahead if pre-registered together |
| C. Human validation | §10.5 | A | None | ~6–8 h across three raters | Automated factor predicts human detection (AUC ≥ 0.65) | If no factor predicts humans, the scorecard is redesigned before use | Viewing protocol approval |
| D. Generation pilot (priority 8) | 4 arms on reserved sentences: C4 baseline; S8d re-cut LoRA; S8d + DurationHead; S8d + weak end guide; ~70 new sentences × 3 seeds | B (choice of arms), C | LoRA retrain 2–5 A100-h; 840 clips at ~2–5 GPU-min each ≈ 30–70 GPU-h; scoring CPU | ~2 days | An arm reduces the timing gap position by ≥ 50 % with articulation non-inferior and no primary factor worse | Stop if no arm moves timing toward the floor; do not scale up | Separate pre-registration and go-ahead |
| E. Personalised motion (priority 9) | §12.2 routes, one at a time | D | Weeks; to be estimated per route | Research | Conditional articulation measure closer to the second-take floor than the best pilot arm | Stop a route if copying (H) rises or conditional fidelity does not improve | Separate go-ahead |

### 13.2 Order in time

```mermaid
gantt
  dateFormat YYYY-MM-DD
  title semg3 similarity roadmap (indicative)
  section Instruments
  Step 0 and checklist 1-6        :a1, 2026-12-14, 3d
  Validation, floors, defects     :a2, after a1, 3d
  section Existing clips
  Priority 5 LoRA distortion      :b5, after a1, 2d
  Priorities 2-4, 6-7             :b1, after a2, 4d
  section Validation
  Human 2AFC                      :c1, after a2, 5d
  section Generation
  Pilot (needs go-ahead)          :d1, after b1, 7d
```

### 13.3 Decision points that return to the user

1. Amendment: decided 2026-12-12, §8.1b adopted.
2. Use of home clips under the day-fold rule, and of the 190 unlabelled conversation clips for statistics.
3. The human-validation viewing protocol.
4. Any generation (phase D) and any WER arm after it.

The running P5 jobs and their readout are not touched by any phase.

---

## 14. Conclusions

### 14.1 Established

- The generator has become far more readable, and no synthetic arm has helped home recognition; these WER results stand [L].
- The pre-registered scorecard as written would measure articulation with outer-lip landmarks (C1) and timing with an edge-biased filter (C2) [V].
- The historical tail gap was overstated by the padding defect; a real gap remains (C4 0.40 s against 0.76 s on heldout30 seed 1) [V].
- The LoRA was trained on clips that end within 0.48 s of the last word (C5) and, for most conversation clips, with the mouth misframed (C6) [V]/[L].
- ApNet-based numbers are in-sample for 31 of the 69 paired real clips (C3) [V].
- B70 and the T_mac reference do not represent the patient's recordings (C4) [V].
- The audio check removes long sentences preferentially (C7) [V].

### 14.2 Uncertain

- Which existing recipe is closest to the patient once the instruments are corrected; whether C4's opening "match" survives an equivalence test.
- Whether the truncated LoRA data causes the short generated tails [H].
- Whether any automated measure agrees with human judgement on 96×96 crops.
- Whether sentence-conditional articulation can be measured reliably with one real take per sentence.
- The exact count behind the review's 2,388 matched pairs [C].

### 14.3 Next

1. Done 2026-12-12: amendment §8.1b adopted and written into `PLAN.md`.
2. With a go-ahead, run phase A: checklist items 1–6 and instrument validation, then the seven re-evaluations on the clips already on disk.
3. Generate again only after the existing videos have been measured with validated instruments.

---

## Appendix A. Source references

### A.1 Project documents

- S1 December 4 audit: [`/Users/preyansh/TREX/auto-avsr/SEMG3_SYNTHETIC_VIDEO_AUDIT.md`](/Users/preyansh/TREX/auto-avsr/SEMG3_SYNTHETIC_VIDEO_AUDIT.md)
- S2 Fable report: [`synvid-audit-similarity-2026-12-11.md`](synvid-audit-similarity-2026-12-11.md)
- S3 Pre-registration: [`PLAN.md` §8.1](../../PLAN.md#L4053) (Appendix B)
- Earlier reviews: [`lit-review-synvid-generators-2026-11-12.md`](lit-review-synvid-generators-2026-11-12.md), [`lit-review-synvid-downstream-2026-11-28.md`](lit-review-synvid-downstream-2026-11-28.md), [`lit-review-text-to-video-generators-2026-11-11.md`](lit-review-text-to-video-generators-2026-11-11.md), [`synvid-pipeline-map-2026-11-22.md`](synvid-pipeline-map-2026-11-22.md), [`ltx-lora-setup-2026-11.md`](ltx-lora-setup-2026-11.md)
- Original protocols: [`plan_semg3_synthetic_video.md`](../../asr_aug/synvid/plan_semg3_synthetic_video.md), [`plan_semg3_text_to_mouth.md`](../../asr_aug/synvid/plan_semg3_text_to_mouth.md), [`plan_semg3_t2m_targeted.md`](../../asr_aug/synvid/plan_semg3_t2m_targeted.md), amendment ledger [`asr_aug/synvid/README.md`](../../asr_aug/synvid/README.md)

### A.2 Code most relevant to this document

| Topic | File |
|---|---|
| Activity, likeness, ApNet | [`t2m2/g4.py`](../../asr_aug/synvid/t2m2/g4.py) |
| Onset and pace | [`a24/pace13.py`](../../asr_aug/synvid/a24/pace13.py), [`a24/es_collect.py`](../../asr_aug/synvid/a24/es_collect.py), [`a24/retime.py`](../../asr_aug/synvid/a24/retime.py) |
| Articulation readout | [`a31/artic.py`](../../asr_aug/synvid/a31/artic.py) |
| Camera conditions | [`a31/handheld.py`](../../asr_aug/synvid/a31/handheld.py), [`a31/h1/h1_warp.py`](../../asr_aug/synvid/a31/h1/h1_warp.py) |
| Generation, audio check, post-processing | [`a24/ltx_run.py`](../../asr_aug/synvid/a24/ltx_run.py), [`a24/gate.sbatch`](../../asr_aug/synvid/a24/gate.sbatch), [`a21/a21_check.py`](../../asr_aug/synvid/a21/a21_check.py), [`a21/a21_post.py`](../../asr_aug/synvid/a21/a21_post.py) |
| LoRA data | [`a24/s8_data.py`](../../asr_aug/synvid/a24/s8_data.py), [`a26/s8c_data.py`](../../asr_aug/synvid/a26/s8c_data.py) |
| Benchmark collector and judge split | [`a22/b22.py`](../../asr_aug/synvid/a22/b22.py), [`a22/j_prep.py`](../../asr_aug/synvid/a22/j_prep.py) |
| Corpus | [`a22/x_prep.py`](../../asr_aug/synvid/a22/x_prep.py), [`a22/x_items.py`](../../asr_aug/synvid/a22/x_items.py) |
| Devcrop (cluster, read-only deliverable) | `/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105/code/ondevice_reference/devcrop.py` |

### A.3 Papers

Distribution metrics: [Ge et al., content bias in FVD](https://arxiv.org/abs/2404.12391) · [Luo et al., JEDi](https://arxiv.org/abs/2410.05203) · [Liu et al., FVMD](https://arxiv.org/abs/2407.16124) · [Jayasumana et al., CMMD](https://arxiv.org/abs/2401.09603) · [Bińkowski et al., Demystifying MMD GANs (KID)](https://arxiv.org/abs/1801.01401) · Gretton et al., A Kernel Two-Sample Test, JMLR 13 (2012) · Székely and Rizzo, Energy statistics, J. Stat. Plan. Inference (2013) · [Ramdas, García Trillos and Cuturi, Wasserstein two-sample testing](https://arxiv.org/abs/1509.02237) · [Lopez-Paz and Oquab, classifier two-sample tests](https://arxiv.org/abs/1610.06545) · [Kynkäänniemi et al., improved precision and recall](https://arxiv.org/abs/1904.06991) · [Naeem et al., density and coverage](https://arxiv.org/abs/2002.09797) · [Alaa et al., α-precision, β-recall, authenticity](https://arxiv.org/abs/2102.08921) · [Meehan et al., data-copying test](https://arxiv.org/abs/2004.05675) · [Bhattacharjee et al., data-copying framework](https://arxiv.org/abs/2302.13181) · [Soloveitchik et al., conditional FID](https://arxiv.org/abs/2103.11521)

Scoring rules and statistics: Gneiting and Raftery, Strictly proper scoring rules, JASA 102 (2007) · [Pacchiardi et al., scoring-rule generative networks](https://arxiv.org/abs/2112.08217) · Schuirmann, two one-sided tests, J. Pharmacokinet. Biopharm. (1987) · Lakens, Equivalence tests, Soc. Psychol. Personal. Sci. (2017) · Field and Welsh, Bootstrapping clustered data, JRSS-B (2007)

Talking heads and lips: [Prajwal et al., Wav2Lip](https://arxiv.org/abs/2008.10010) · [Yaman et al., AV-HuBERT sync metrics](https://arxiv.org/abs/2405.04327) · [THEval](https://arxiv.org/abs/2511.04520) · [PVSync](https://arxiv.org/abs/2610.09223) · [AUE-L](https://arxiv.org/abs/2506.22044) · [Haliassos et al., LipForensics](https://arxiv.org/abs/2012.07657) · [Prajwal et al., Lip2Wav](https://arxiv.org/abs/2005.08209) · [Thambiraja et al., Imitator](https://arxiv.org/abs/2301.00023) · [Ma et al., StyleTalk](https://arxiv.org/abs/2301.01081) · [TalkLip](https://arxiv.org/abs/2303.17480)

Speech and synthetic data: [TTSDS2](https://arxiv.org/abs/2506.19441) · [F5-TTS dysarthric fairness](https://arxiv.org/abs/2508.05102) · [SynthVSR](https://arxiv.org/abs/2303.17200) · [synthetic-sample selection for ASR](https://arxiv.org/abs/2306.00998) · [Synt++](https://arxiv.org/abs/2110.11479) · [FID and downstream accuracy](https://arxiv.org/abs/1905.10887) · [Haliassos et al., USR](https://arxiv.org/abs/2411.02256) · Chandrasekaran et al., The natural statistics of audiovisual speech, PLoS Comput. Biol. (2009), [PMC2700967](https://pmc.ncbi.nlm.nih.gov/articles/PMC2700967) · [Zhou et al., HYPE](https://arxiv.org/abs/1904.01121)

---

## Appendix B. Original pre-registration (historical record)

The text below is `PLAN.md` lines 4050–4125 as they stood on 2026-12-12 (file SHA-256 `5848873677901204478e70f30d7ee1d3ace7a9379098bd0c8273a52158ceebff`). It is reproduced unchanged and is not modified by this document.

````markdown
## 8. Audit + similarity-metric report (2026-12-11; Preyansh: judge synthetic video by similarity to the real distribution, not WER; "Dont implement anything")
Report only, nothing run or built: `docs/investigations/synvid-audit-similarity-2026-12-11.md` (issues and fixes, literature on distribution metrics, a factorised similarity scorecard design, ranked directions). No experiment in it is pre-registered or launched; each needs its own go-ahead.

### 8.1 Similarity scorecard: validation, then re-rank of the clips already on disk (pre-registration 2026-12-12, before any code or job; Preyansh: "Yes, pre-register")
Goal 1 only. Question: which existing recipe's clips are closest to the patient's real clips, measured without WER? **No code is
written and no job is submitted by this entry**: writing `asr_aug/synvid/a32/` and launching need a separate go-ahead. No generation
in any step. Outputs (counts and distances only) under `/scratch/pa2753/synvid/a32/`; patient frames stay on Torch.

**8.1.0 Step 0, inventory (CPU, read-only; may amend this entry as 8.1a before any distance is computed).** Count clips per run
below; list devcrop npz keys per group (`gray96`, `missing`, `points`, `matrix`, `center`, `aperture`); count B70 sentences with a
second real take (same text, same device); count MacBook pool clips whose text is not a B70 sentence; check model files on Torch.
A run with < 80 % of its expected clips is left out and named.

**8.1.1 Sets.**
- Paired, tier A (B70, 69-70 sentences, seeds 1/3/5): real, zs2, k1a, c4, v4, v7, c4home, c4homeR, c4homeO, s8c, c4x, s8cx
  (`a22/b/runs.tsv`). Tier B (heldout30 only, seeds 1/3/5): v5 (DurationHead), es06, es10; descriptive single-seed: K3, retimed zs.
- Unpaired pools (descriptive): x1200_v7, C2 (x1200_v7h1 / h2), C2X (x1200_v7x1 / x2), hh, c4s100, c4rt.
- References: **T_mac (primary)** = all MacBook pool clips (s3, s3ov) whose text is not a B70 sentence; **T_home (secondary)** = the
  193 in-home clips; T_iph (v34 + real) descriptive for F2 / F3 only.
- Floor set **R0** = the real B70 clips recorded on MacBook (expected 57: conf40 40 + heldout30 17). R0 has the recipes' sentences
  and the recipes' first-frame device, so d(R0, T_mac) is what a perfect generator would score.
- Far anchor = zs2 (two-stage zero-shot LTX).

**8.1.2 Factors (stage 1: nothing to download).** Per-clip features, then one distance per factor.
| factor | per-clip features | distance to the reference |
|---|---|---|
| F2 articulation | from devcrop `points` (11 / 17 lip midline, 8 / 14 corners, as `a31/handheld.py`): aperture / width series, 3-frame smoothing, inside the active span: open_p95, open_rng, open_act, speed_act, speed_act / open_rng, width range, peak modulation frequency (1-10 Hz) | mean over features of the 1-D Wasserstein-1 distance, each feature scaled by its T_mac SD |
| F3 timing | lead, active span, tail, s per word, clip length per word, audio onset (`a24/pace13.py` definitions) | same |
| F1 low-level appearance | mouth-ROI brightness, contrast, Laplacian variance at fixed scale (`a24/audit.py` ROI), mouth px | same |
| F6 capture | jitter, drift, roll SD, yaw, mouth / frame (`a31/handheld.py`) | same |
| **F4 reader space (headline)** | frozen **stock** USR 2.0 Huge encoder output, mean over frames, L2-normalised. J is not used as the primary: T_mac holds J's training clips and R0 does not | (a) classifier two-sample AUC: PCA 32 fitted on T_mac, logistic regression, 5 folds grouped by sentence, class-balanced; (b) unbiased MMD^2, RBF kernel, bandwidth = median heuristic on T_mac; (c) density / coverage k = 5, descriptive |
| F7 copying | stock-encoder nearest neighbour of each synthetic clip among the S8b LoRA training clips | share closer than the median real-real nearest-neighbour distance; descriptive |
ApNet is replaced by landmarks for F2 / F3 activity; the ApNet-vs-landmark aperture correlation is reported on real and on generated
clips (audit item 2.1 #3). Activity threshold = 0.25 x p95 of T_mac velocity; lead / active / spw are also reported at 0.15 and
0.35 (sensitivity, not a rule). Stage 2 (DINOv2 mouth-crop features, V-JEPA / VideoMAE-v2 video features, per-viseme mouth shape)
needs a model download and is **not part of this entry**.

**8.1.3 Scale.** Per factor and recipe X: d(X) = mean over seeds of D(X_seed, T). Floor d0 = D(R0, T); far d_far = d(zs2).
**Gap position p(X) = (d(X) - d0) / (d_far - d0)**: 0 = real floor, 1 = two-stage zero-shot. CI = 10k bootstrap over sentences
(X, R0 and zs2 resampled together; T fixed; classifier scores are the out-of-fold scores, not refitted). Headline
H(X) = AUC(X vs T_mac) - AUC(R0 vs T_mac). The same against T_home, plus d(R0, T_home) = how far real MacBook clips are from home.

**8.1.4 Validation, read before any ranking (frozen).**
1. **Floor**: d0 lies inside the central 95 % of 200 sentence-disjoint split-half distances of T_mac at n = |R0|. Outside -> R0 is
   atypical for that factor; reported, floor kept.
2. **Separation**: d_far - d0 CI lower > 0. A factor that cannot tell two-stage zero-shot from real is **dropped from the ranking**.
3. **Planted defects on R0** (real clips, so the truth is known): retime x1.2 and x1.46 (`a24/s3.py` rule) -> F3; mouth blur sigma
   1 and 3, stutter st5 (`a31/d/d_decode.py` views) -> F4; contrast x0.75 and brightness +24 -> F1; the crf-12 mp4 round trip alone
   -> nothing. Pass per factor: the strong level is above the split-half 95 % range and the weak level lies between floor and strong;
   the round trip stays inside the range. F6: hh (camera motion transferred) is closer to T_home than C2 with CI excluding 0.
   A factor that fails is dropped or repaired (repair = an amendment written before re-running).
4. If F4 fails 2 or 3, there is no headline and the result is the factor table only.
5. Descriptive only: order real < c4 / v7 < k1a < zs2. Not a pass rule, because that order came from J WER (changed from the
   report's section 4.3, which listed it as a check).

**8.1.5 Ranking rule (frozen).** "X is closer to real than Y" = H(X) - H(Y) < 0 with CI upper < 0 **and** no valid factor where Y's
gap position is lower with CI excluding 0. Factors that disagree -> "mixed", reported per factor, no winner. If every recipe has
AUC >= 0.98 the headline is saturated and (b) MMD^2 replaces it in the rule. Tested contrasts, Holm over 5, all others descriptive:
(1) c4 vs v7; (2) s8cx vs c4; (3) v5 vs c4 (heldout30); (4) es06 vs c4 (heldout30); (5) k1a vs zs2.
Paired F2 / F3 (sentence-matched, as `a31/artic.py`): equivalence by TOST, margin = central 90 % of the second-take real-real
difference if >= 20 sentences have a second take, else +-10 % of the real mean, labelled as the weaker margin.
Also reported: Spearman (average ranks) of H against J WER over recipes, and every recipe whose rank differs by >= 3.

**8.1.6 Expectations, written now.** F2: c4 closer than v7 (7.31.2 opening 1.00x vs 1.25-1.36x). F3: v5 and es06 closer than c4.
Headline saturates (P ~70 %), so MMD^2 does the ranking. P(any recipe at the real floor on the headline) < 5 %. F6: C2 closer to
T_home than x1200_v7 in framing, hh closer than C2 in motion.

**8.1.7 What this does not do.** No WER arm, no generation and no LoRA training follow from any result; a "closer" recipe is a
finding, and the next step goes back to Preyansh. Similarity is not usefulness (FID vs downstream accuracy r 0.16, 1905.10887).
Limits: 57 floor clips and 69 sentences per recipe; one reader family for the headline; text differs between recipes and T_mac
(the floor carries the same difference).

**8.1.8 Cost and placement (when launched).** Step 0 ~10 min CPU. Encoder features for ~9k clips ~1-2 GPU-h; statistics ~1 h CPU.
Torch, CPU sbatch for everything except the encoder pass; account by the sshare check at launch. Running P5 / LP / D30_5k_3k jobs
are not touched. Open choices of the report taken at their defaults: targets = T_mac and T_home reported separately; no human
blind check; no new goal-2 arm until a recipe passes this scorecard.
````

---

## Appendix C. Amendment 8.1b (adopted 2026-12-12)

Status: **adopted** 2026-12-12 (Preyansh: "adopt 8.1b"). Written into [`PLAN.md` §8.1b](../../PLAN.md#L4127), directly after §8.1, which is kept as written. `PLAN.md` §8.1b is the governing text: it makes the items below concrete (thresholds, units, checks, cost). This appendix is the summary it came from. Adoption is not a go-ahead to write code or submit jobs; that still needs its own OK.

1. **Targets.** Replace "T_mac primary, T_home secondary" by T_all (observed proportions, §3.2) plus T_mac, T_iph, T_conv and T_home separately; T_home by day fold.
2. **Aperture.** In F2 and F3 use points 22/26 (or the stored `aperture`); report outer height 11/17, width 8/14 and lip thickness as separate features.
3. **Smoothing and activity.** Replace zero-padded three-frame smoothing by edge-replicate smoothing and a sustained-activity rule; validate the detector against forced alignment (§10.1) before any timing distance; keep the 0.15/0.35 threshold sensitivity as a report.
4. **Spectrum.** Compute the 1–10 Hz modulation spectrum on series without the three-frame filter, corrected for the devcrop EMA; report the 2–7 Hz band share and the centroid instead of the peak.
5. **Headline.** Remove the C2ST AUC headline. Primary factors A, B, C rank recipes under the rule of §9.8; F4 (reader space) and F5 become diagnostics; add a second reader family.
6. **Camera and audio.** Move F6 (camera) to a supporting assessment and the audio onset out of F3 into an audiovisual diagnostic.
7. **Conditional measure.** Add the conditional energy score and paired DTW on B70, with sentence-swap and frame-shuffle validation.
8. **Instruments.** Overlap audit as a hard check; ApNet excluded from scoring; landmark validation on generated frames.
9. **Original attempts.** Pair recipes on original-seed attempts regardless of the audio result (devcrop for the missing ones), with the audio result as a covariate.
10. **Clustering.** Bootstrap by template and session for pools, by sentence for B70, by day for home.
11. **Equivalence.** TOST with a power check; "not resolved" when the margin is undetectable.
12. **Human validation.** Add §10.5 as a validation step whose result is read before any ranking is published.
13. **Unchanged.** No WER in any decision; no generation; Holm over the tested contrasts; floors and far anchor; outputs on Torch only.

---

## Appendix D. Comparison tables

### D.1 Review claims against verification

| Claim (S4) | Verified here | Label |
|---|---|---|
| Inner-lip indices 22 and 26, not 11 and 17 | Yes; layout read in `devcrop.py`; closed-mouth ratios measured | [V] |
| Zero-padding artefacts in activity detection | Yes; quantified on heldout30 seed 1 | [V] |
| Measurement-model overlap with 31 of 69 real benchmark recordings | Yes; ApNet pack holds 31 of 40 conf40 real clips | [V] |
| Benchmark composition mismatch | Yes | [V] |
| 337 of 359 generator training recordings shortened | Yes | [V] |
| Phone-training crop defect, 59 of 70 | Ledger; code path traced by S1 | [L]/[R] |
| Audio-based selection bias and retry mismatches | Yes; drop rate by length; retry counts | [V] |
| Non-significance read as equivalence | Yes; `artic.py:97` | [V] |
| Reference-frame reuse and session dependence | Yes; 217 templates for 1,200 prompts | [V] |
| 1,414 recordings | Reconstructs exactly (§3.1) | [V] |
| 210 verified original pairs (C4/V7) | 210 original attempts per recipe; 204 both pass | [V] |
| 2,388 matched original pairs (S8b/S8c) | 2,400 matched attempts; 1,944 both pass; 2,388 not reproduced | [C] |
| 90 original attempts per configuration | Yes (V5, es06, es10, C4) | [V] |
| 2,074 original clips and 2,049 transformed | Yes | [V] |
| Torch launcher ignores the extra-real manifest | Yes, still true | [V] |

### D.2 Recorded gaps against corrected measurements

| Property | Recorded real / synthetic | Corrected or qualified |
|---|---|---|
| Trailing stillness | 0.76–0.84 s / 0.04–0.3 s | heldout30 seed 1, edge padding: real 0.76 s, C4 0.40 s, V7 0.16 s, endsil 0.6 1.08 s |
| Visual lead | 0.08–0.12 s / 0.04–0.38 s | Edge padding: real 0.12 s, C4 0.20 s, V7 0.08 s (seed 1) |
| Mouth opening p95 | 0.422 / V7 0.569, C4 1.00× | ApNet in-sample for 31/69 real clips; to be re-measured with inner landmarks |
| Closed-mouth inner aperture (p5) | not recorded | real 0.006, C4 0.009, V7 0.023 [V]; V7 may close incompletely [H] |
| Audio onset | 0.04 s / ~0.6 s | Unaffected by the padding defect (energy-based) |
| Seconds per word | 0.39 / 0.55–0.61 | Span inherits the padding defect; re-measure |
| Camera jitter | 0.042 home / 0.021–0.025 | Landmark-based; unaffected |

### D.3 B70 readability (context only, not a similarity measure) [L]

| Recipe | Stock | J | J − real |
|---|---|---|---|
| real | 0.189 | 0.078 | — |
| zs2 | 0.454 | 0.418 | +0.341 |
| k1a | 0.331 | 0.270 | +0.193 |
| C4 | 0.216 | 0.207 | +0.131 |
| V4 | 0.213 | 0.168 | +0.092 |
| V7 | 0.212 | 0.165 | +0.089 |
| C1 (home frames) | 0.448 | 0.368 | +0.292 |

---

## Appendix E. Terminology

| Term | Meaning |
|---|---|
| B70, heldout30, conf40 | Generator benchmark: 30 sentences excluded from generator training plus 40 MacBook sentences never spoken in iPhone clips |
| R0 | Real B70 clips, used as the paired floor |
| zs2, k1a | Two-stage and one-stage zero-shot LTX-2.5 |
| S8a, S8b, S8c, S8d | LoRAs: all 841 clips; 359 iPhone clips; S8b re-cut with corrected framing; proposed re-cut with natural tails |
| C4 | S8b LoRA + one-stage generation |
| V4, V5, V7 | C4 + video CFG 4; + DurationHead automatic length; + articulation prompt |
| es06, es10 | C4 + end-silence guide at strength 0.6 / 1.0 |
| C1, C1O, R | C4 with home first frames; outpainted MacBook framing; corrected re-crop without generated pixels |
| C2, C2X, hh | V7 pools from home first frames with S8b; with S8c; C2 with real home camera motion |
| x1200_v7 | V7 pool from MacBook first frames (1,051 of 1,200 kept) |
| J | Patient-tuned USR judge trained without B70 text |
| ApNet | CNN regressor of mouth opening from the 96×96 crop |
| Devcrop | Phone-pipeline mouth crop and landmarks |
| Chain / plain | Recogniser with / without language-model re-ranking |
| Gap position $p$ | 0 at the real floor, 1 at the zero-shot anchor |
| Floor | Distance between two disjoint real samples of matched size |
| TOST | Two one-sided tests for equivalence |
| C2ST | Classifier two-sample test |
| Day fold | Home days split into fold 1 (10-28, 10-29, 11-02) and fold 2 (10-30, 10-31, 11-03, 11-04) |

---

## Appendix F. Reproducibility

### F.1 State

- Repository: `/Users/preyansh/TREX/auto-avsr-realtime`, branch `synvid-a22-meeting`, HEAD `ea1153620ffc16f52edae00a1b25fb3b78dbe7ec`, with the untracked directories listed in E8.
- Source hashes (SHA-256): `PLAN.md` `5848873677901204478e70f30d7ee1d3ace7a9379098bd0c8273a52158ceebff`; S2 `8b0117744e113b5db896884be9235aa3b777d1926a632993fc4e3dae9d5d362f`; S1 `696e31f089d9f466868680d70e191e2d0516067c1d4e70f7d26339f5249d6fe4`; S4 `e423aed76415c72700bdb35aae0429f4608cc31a4bdc282305838434f828ab36`.
- After adoption (2026-12-12), §8.1b was inserted after `PLAN.md` line 4125. Lines 4050–4125 (§8 and §8.1, reproduced in Appendix B) are unchanged: their SHA-256 is `0ca9d615d6c0bdc168c3d6dda1cb55c52c97b902692825b9125a57457196c2e9` before and after.
- Torch access: the user's ssh master socket; every command read-only; nothing written on the cluster; patient frames not copied; only counts and summary statistics left Torch.

### F.2 Verification steps (2026-12-12)

| Finding | Method |
|---|---|
| Landmark layout | Read `devcrop.py` (`mo = t[self.mouth]`, 20 mouth points = 68-point 48–67; aperture `mo[14] − mo[18]`) and `a31/handheld.py` (corners 8/14, mouth 8:28) |
| Closed-mouth ratios and padding effect | Short read-only Python probe on Torch (about one minute): landmark ratios for heldout30 real, C4 s1, V7 s1, endsil 0.6 s1; activity span with `mode="same"` against `np.pad(..., mode="edge")`, threshold `thr_speed` from `a21/ltx/g5/g4_report.json` (0.6653) |
| ApNet overlap | Loaded `t2m2/gen/pack.pt`; intersected training and validation IDs with the npz IDs of the B70 real rows |
| LoRA truncation | Joined `a24/s8/dataset_iphone.jsonl` with render records (`a21/lora/render_*.jsonl`, `a24/s8/render_*.jsonl`) and `t2m2/align/video_align.jsonl`; compared F with source frames and last-word end |
| Inventory | Session descriptions and manifests in the patient data tree (read-only); union of take IDs over `a29/split/roles` (excluding `t_syn570`), `a25/man/trall.jsonl` and `t2m2/pool/pool.jsonl` |
| B70 composition | `pool.jsonl` roles and sources of the B70 real npz; `template` field of the B70 items |
| Retries and pairs | `check.jsonl` of every run in `a22/b/runs.tsv`, of `a27/x/gen_F*_c*` and `a31/c2x/x/gen_F*_c*`; counts of original-seed passes and retries |
| Audio-filter bias | `a22/x/items_0_c*_v7/items.jsonl` joined with `a22/x/gen_v7_c*/check.jsonl`; drop rate by word count and corpus |
| Launcher parity | `grep -c XJ a24x/code/t.sbatch` on Torch → 0 |
| Running jobs | `squeue -u pa2753`: P5 gate c12/c13 running, manifests pending |

### F.3 Probe output (heldout30, seed 1)

```
THR 0.6653406207139289
real_h  zero n 30 lead_med 0.08 tail_med 0.76 start_at_edge 12 end_at_edge 4
real_h  edge n 30 lead_med 0.12 tail_med 0.76 start_at_edge 2  end_at_edge 2
real_h  closed-lip p5 ratio: outer 11-17 0.354 inner 22-26 0.006
c4_s1   zero n 29 lead_med 0.04 tail_med 0.04 start_at_edge 13 end_at_edge 15
c4_s1   edge n 29 lead_med 0.20 tail_med 0.40 start_at_edge 5  end_at_edge 4
c4_s1   closed-lip p5 ratio: outer 11-17 0.395 inner 22-26 0.009
v7_s1   zero n 29 lead_med 0.04 tail_med 0.04 start_at_edge 14 end_at_edge 23
v7_s1   edge n 29 lead_med 0.08 tail_med 0.16 start_at_edge 4  end_at_edge 6
v7_s1   closed-lip p5 ratio: outer 11-17 0.419 inner 22-26 0.023
es06_s1 zero n 29 lead_med 0.00 tail_med 1.08 start_at_edge 16 end_at_edge 0
es06_s1 edge n 29 lead_med 0.04 tail_med 1.08 start_at_edge 6  end_at_edge 0
es06_s1 closed-lip p5 ratio: outer 11-17 0.367 inner 22-26 0.006
```

The probe uses one seed and 29–30 clips per set; it shows the size and direction of the defect, not final values. Phase A recomputes everything with validated instruments.

