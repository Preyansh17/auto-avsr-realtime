# A21 results (round 2: other generators, small-set screen)

Rules: README amendment A21 (frozen 2026-11-12 before any job). Outputs: `/scratch/pa2753/synvid/a21/`.
Readout: in-home 193 clips / 1,116 words, model alone, WiSE 0.75, beam 10, CTC 0.1, word errors summed over seeds 1-5
(5,580 words). Reference arm R = A20 arm R, 605 errors. Paired clip bootstrap, 4,000 draws.
"promising" = arm - R <= -25; "harm" = CI lower > 0.

## Step 2: small-set screen, own generator G0 (R + 100 known-word clips) — no change

| set | R | R + 100 G0 | diff [95 % CI] | reading |
|---|---|---|---|---|
| in-home (5,580 words) | 605 | 641 | +36 [-12, 80] | no change |
| new-word test `a19_s3_oov` | 40 | 47 | +7 [-5, 22] | no change |
| open-vocab test `a19_s3ov_test` | 128 | 138 | +10 [-4, 24] | no change |
| seen-phrase test `a19_s3_test` | 5 | 5 | 0 | no change |

Per seed in-home: R 128 / 126 / 125 / 119 / 107, arm 125 / 130 / 134 / 135 / 117. Same direction as A20 (+29 with 285
clips). G0 is not confirmed and not carried to step 7. It stays only as the reference dose for a mix arm.

## Step 2b: synthetic pre-training (2,850 G0 clips, then the real-only recipe) — no change

| set | R | P | diff [95 % CI] | reading |
|---|---|---|---|---|
| in-home (5,580 words) | 605 | 588 | -17 [-75, 37] | no change |
| new-word test `a19_s3_oov` | 40 | 47 | +7 [-2, 19] | no change |
| open-vocab test `a19_s3ov_test` | 128 | 114 | -14 [-34, 3] | no change |
| seen-phrase test `a19_s3_test` | 5 | 6 | +1 [0, 3] | no change |

Per seed in-home: P 112 / 134 / 113 / 120 / 109. -17 is inside seed noise and does not reach the -25 bar, so no
confirm run by the frozen rule. Caveat: arm P gets 2,000 updates in total (1,000 + 1,000) and R gets 1,000, so even a
real gain here could not be credited to the generated clips without a 2,000-update real-only control.
Seed 1 was preempted during evaluation and requeued; training had finished, evaluation was redone (job 22813613).

Jobs: generation 22813594; G0s 22813596, 22813606, 22813607, 22813609, 22813610; P 22813613-22813617.
Score file: `a21/score_G0s_P.json`. GPU time: about 0.6 h generation + 2.4 h G0s + 4.8 h P.

## Step 0: capture-covariate diagnostic — one covariate matters (mouth position in the frame)

Errors per word, top vs bottom tercile of each covariate, 193 in-home clips, 605 errors (`a21/cov/report.json`, job 22814023).

| covariate | ratio top/bottom [95 % CI] | matters | in-home median | pool median |
|---|---|---|---|---|
| mouth offset from frame centre / width | 2.23 [1.28, 3.94] | yes | 0.342 | 0.146 |
| brightness of the crop | 0.55 [0.26, 0.99] | yes (weak) | | |
| contrast | 1.83 [1.00, 3.39] | no | | |
| frames per word | 1.61 [0.84, 2.99] | no | | |
| face scale | 0.56 [0.28, 1.05] | no | 0.197 | 0.286 |
| roll, left-right asymmetry, blur, frame jitter, missing frames, aperture range | 0.65 to 1.08, CI includes 1 | no | | |

- Clips where the mouth sits far from the frame centre have about 2.2 times the error rate of clips where it is near
  the centre. Darker crops have about 1.8 times the error rate of brighter ones (13.3 % vs 7.3 %); this one would not
  survive a Holm correction over 11 covariates.
- Caveat: in-home videos are 1080x1920 portrait, most training videos are 1920x1080 landscape, and the offset is
  divided by the frame width, so the in-home vs pool gap (0.342 vs 0.146) is inflated by orientation. The tercile
  contrast is inside the in-home clips only (all portrait), so it is not affected.
- Observational: off-centre clips may differ in other ways (distance, angle, session). It says where errors sit, not
  what causes them.
- Correction: the first run (job 22813618) used the npz `center` field, which is constant; fixed and rerun before any
  interpretation. Old report kept as `a21/cov/report_v1_centre_bug.json`.
- By the frozen rule PLAN 6.3 step 5 (capture augmentation) is now eligible. It needs a go.

## Step 5: phone-like re-capture of the real training video (arm F) — no change

Design: README A21 "Step 5 design". 569 of the 570 unique training clips re-captured (`devcrop.py --rawaug 1`, 1 dropped for
missing frames), added to R as extra training rows. Seeds 1-5, same recipe and readout.

| set | R | R + re-captured copies | diff [95 % CI] | reading |
|---|---|---|---|---|
| in-home (5,580 words) | 605 | 641 | +36 [-8, 77] | no change |
| new-word test `a19_s3_oov` | 40 | 46 | +6 [-3, 17] | no change |
| open-vocab test `a19_s3ov_test` | 128 | 141 | +13 [-9, 33] | no change |
| seen-phrase test `a19_s3_test` | 5 | 5 | 0 | no change |

Per seed in-home: F 127 / 113 / 128 / 125 / 148. Descriptive split by the step-0 covariate (mouth offset from frame centre):

| in-home tercile | R | F | diff |
|---|---|---|---|
| mouth near centre (64 clips) | 128 | 148 | +20 |
| middle (65 clips) | 205 | 238 | +33 |
| mouth far from centre (64 clips) | 272 | 255 | -17 |

The off-centre clips move the right way and the other two thirds move the wrong way; none of the three is tested and the
sum is not better. Not promising, no confirm run. Step 5 is closed at this dose (one copy per clip, strength 1.0).
Jobs: re-capture 22854001 (CPU, 5 min); training 22854134-22854139 (seeds 1, 2, 4 preempted late and requeued, resumed).
GPU time about 2.5 h. Files: `a21/score_F.json`, `a21/cov/arm_F_centre_off.json`, `a21/cov/arm_F_brightness.json`.

## Steps 1 and 4: generator gates (LTX-2.5, MOVA)

- Shared inputs built: 30 first frames + prompts (`a21/gate/items.jsonl`, 127 s of video per pass).
- LTX-2.5: weights downloaded 2026-11-12 (75 GB, `models/ltx-2.5`). First gate job 22858157 failed after 2 min in the text
  encoder: torch 2.13 routes one op to a triton kernel, and triton cannot build its driver on the compute nodes (no
  `Python.h`). Fix: `torch._native.triton_utils.deregister_op_overrides()` at start-up (native kernels instead). Resubmitted
  as 22858804.
- MOVA-720p: weights downloaded (73 GB). Environment build is run by the user (`a21/mova_env.sh`); the first attempt
  failed on dependency resolution (transformers 4.12.2 needing a Rust build), the script now pins diffusers 0.36.0,
  transformers >= 4.51 and torch 2.13.

### LTX-2.5 gate G5: PASS (job 22870264)

| | label-verified | validity | readability (<= 0.372) | pooled WER | sharpness (>= 0.7) | likeness in band |
|---|---|---|---|---|---|---|
| LTX-2.5 (30 clips) | 30/30 (31 attempts) | 1.00 | 0.314 | 32.7 % | 0.85 | yes |
| real clips, same sentences | | 1.00 | 0.231 | 23.3 % | 1.02 | yes |

- Whisper-large-v3 heard the exact sentence on 29 of 30 first attempts; one needed seed 2.
- About 90 s per clip on one H200 with CPU offload (`--offload cpu --max-batch-size 4`, 256 GB host RAM).
- Further failures fixed on the way (in order): CUDA out of memory with all weights on the GPU (offload); "Inference
  tensors cannot be saved for backward" (run under `torch.inference_mode()` like the repository's `main()`); triton
  compile in the video decoder needing `Python.h` (headers from uv's standalone CPython 3.12.15, `C_INCLUDE_PATH`).
- Screen entry: yes. Step 3 arm `ltx` launched: S100 generation job 22882000, training seeds 22882001-22882012.

### Step 3, arm `ltx`: R + 94 LTX-2.5 clips — no change in-home, harm on the open-vocab set

94 of the 100 S100 sentences label-verified (2 attempts), all 94 with a valid crop.

| set | R | R + 94 LTX-2.5 | diff [95 % CI] | reading |
|---|---|---|---|---|
| in-home (5,580 words) | 605 | 640 | +35 [-11, 82] | no change |
| new-word test `a19_s3_oov` | 40 | 40 | 0 [-13, 16] | no change |
| open-vocab test `a19_s3ov_test` | 128 | 144 | +16 [1, 34] | **harm** |
| seen-phrase test `a19_s3_test` | 5 | 5 | 0 | no change |

Per seed in-home: 128 / 129 / 128 / 128 / 127. Same size and direction as G0 (+36): a generator that passes the
readability gate by a margin still adds errors at this dose. Not promising, no confirm. a1.0 (descriptive): +11 [-27, 50].
Jobs: generation 22882000 (preempted once, resumed), training 22882001-22882012. File `a21/score_ltx.json`.

### Step 10, LTX-2.5 audio-to-video gate: FAIL, kill rule fires (job 22933846)

Driving audio for the 30 gate sentences made with the pool recipe (`a21/drive`): 30/30 exact whisper match (28 first
attempt, 2 second). 30 clips, ~104 s each.

| | validity | readability (<= 0.372) | pooled WER | sharpness | mouth range / speed / s per word | in band |
|---|---|---|---|---|---|---|
| LTX-2.5 audio-driven | 1.00 | **0.753** | 82.7 % | 1.26 | 0.231 / 1.31 / 0.418 | no |
| LTX-2.5 text-driven (step 1) | 1.00 | 0.314 | 32.7 % | 0.85 | 0.366 / 1.89 / 0.587 | yes |
| real clips | 1.00 | 0.231 | 23.3 % | 1.02 | 0.401 / 2.41 / 0.398 | yes |

Sharp frames but the mouth barely moves (range and speed below the real band): the model does not follow our driving
audio closely enough to read. Readability > 0.6, so audio-driven LTX is closed (no step 12 LoRA). The same model
driven by its own prompt and its own generated audio is far more readable.
First attempt (22932290) failed: the LTX audio encoder takes 2-channel audio; a stereo copy of each mono clip is fed now.

### Steps 4 and 11: MOVA-720p and Wan2.2-S2V-14B gates — both FAIL, kill rule fires

| generator | label-verified | validity | readability (<= 0.372) | pooled WER | sharpness | mouth range / speed / s per word | in band |
|---|---|---|---|---|---|---|---|
| MOVA-720p (text-driven) | 22/30 (40 attempts) | 1.00 | **0.738** | 71.7 % | 0.82 | 0.269 / 1.46 / 0.539 | no |
| Wan2.2-S2V-14B (audio-driven) | 30/30 | 1.00 | **0.964** | 103.0 % | 0.87 | 0.277 / 1.60 / 0.520 | no |
| real clips | | 1.00 | 0.231 | 23.3 % | 1.02 | 0.401 / 2.41 / 0.398 | yes |

- MOVA: whisper heard the exact sentence on only 55 % of attempts (yield 22/30, above the 15 floor); ~13-16 min per clip
  on an H200 (job 22870265, preempted and requeued; resume job 22881386). Fix on the way: an empty stand-in for MOVA's
  bitsandbytes optimiser registry module, imported at start-up but not used for inference.
- Wan2.2-S2V: ~12 min per clip (job 22942348); model output 16 fps, resampled to 25 fps. Env by the user (`a21/wan_env.sh`);
  `peft >= 0.17` added after the first job (22941641) failed on import.
- Both closed, no fine-tune. Every external generator except text-driven LTX-2.5 fails the kill rule; the mouth moves
  less and slower than the patient's in all of them.

### Step 3, mix arm (G0 + LTX-2.5): no change, largest increase of the round

Frozen design: 100 clips, equal parts per passing generator incl. G0, sentences split in list order. Passing: G0 and
LTX-2.5 text-driven. `man/mix.jsonl` = G0 clips of S100 sentences 1-50 (50) + LTX-2.5 clips of sentences 51-100 (48 of
50 label-verified) = 98 clips.

| set | R | R + 98 mixed clips | diff [95 % CI] | reading |
|---|---|---|---|---|
| in-home (5,580 words) | 605 | 649 | +44 [-7, 92] | no change |
| new-word test `a19_s3_oov` | 40 | 44 | +4 [-7, 18] | no change |
| open-vocab test `a19_s3ov_test` | 128 | 139 | +11 [-6, 30] | no change |
| seen-phrase test `a19_s3_test` | 5 | 5 | 0 | no change |

Per seed in-home: 126 / 132 / 128 / 131 / 132. Source variety does not help: the mix is no better than either source alone.
Jobs 23013120-23013131. File `a21/score_mix.json`.

## A21 outcome: closed, no promising arm (frozen stop rule)

| arm | in-home vs R = 605 | reading |
|---|---|---|
| G0, 100 clips | +36 [-12, 80] | no change |
| P, pre-training on 2,850 G0 clips | -17 [-75, 37] | no change (2,000 vs 1,000 updates) |
| F, 569 re-captured real clips | +36 [-8, 77] | no change |
| ltx, 94 LTX-2.5 clips | +35 [-11, 82] | no change; open-vocab harm |
| mix, 50 G0 + 48 LTX-2.5 | +44 [-7, 92] | no change |

Gates: LTX-2.5 text-driven pass (0.314); LTX-2.5 audio-driven 0.753, MOVA 0.738, Wan2.2-S2V 0.964 all killed.
Every arm that adds new clips to the real-only recipe points the wrong way (+35 to +44); only pre-training points the
right way and is below the bar. Steps 6, 6b, 7, 8, 9, 12 do not run by their conditions (6 is eligible but needs a go,
and step 3 gave no sign a better LTX would help). GPU time for A21: about 45 GPU-h.

## Retrain on an extra test set (runs2, 2026-11-13): A21 null confirmed, nothing promising on the new set

Design: README A21 "Retrain for an extra test set". All arms retrained (seeds 1-5, `a21/runs2/`), R retrained as the
reference; new set `a21_v34_test` (`dc_v34_test`: 57 phone clips, 358 words, 2026-10-28 open-vocab v3.4 session, no
sentence in training or in-home). Errors summed over seeds 1-5, WiSE 0.75, diff vs runs2 R [95 % CI].

| arm | in-home (R 598) | new-word oov (R 40) | open-vocab (R 136) | seen-phrase (R 5) | **v34 test (R 120)** |
|---|---|---|---|---|---|
| R2k, real only, 2,000 updates | -3 [-35, 27] | -8 [-19, -1] | -3 [-19, 12] | +1 [0, 3] | -8 [-24, 4] |
| G0s, + 100 G0 clips | +32 [0, 67] | +11 [0, 25] | +14 [-6, 37] | 0 | -12 [-30, 5] |
| P, pre-train on 2,850 G0 clips | +25 [-13, 64] | -4 [-19, 8] | -16 [-38, 3] | +2 [0, 6] | -22 [-60, 11] |
| F, + 569 re-captured real clips | +22 [-14, 58] | +6 [-2, 14] | +3 [-22, 28] | 0 | -9 [-25, 6] |
| ltx, + 94 LTX-2.5 clips | +22 [-14, 59] | 0 [-12, 12] | +3 [-18, 24] | 0 | +10 [-6, 29] |
| mix, + 50 G0 + 48 LTX-2.5 | **+54 [11, 101], harm** | 0 [-9, 9] | +2 [-18, 19] | 0 | +6 [-16, 32] |

- Replication: R 598 vs 605 in the first screen (seed noise). P in-home flips from -17 to +25, so its first-screen -17 was
  noise; G0s, F, ltx, mix land on the same side as before (+22 to +54). The mix arm now reaches harm in-home.
- New set (v34): the three G0-based / re-capture arms point the right way (-9 to -22) and LTX-based arms the wrong way,
  but every CI includes 0 and none reaches the -25 bar. R2k (-8) gets part of P's -22 from training length alone.
- R2k on the new-word set: -8 [-19, -1], the only CI below 0 in this table; below the frozen -25 bar, so not a finding.
- Conclusion unchanged: A21 stays closed. Jobs 23027246-23027303 (~20 GPU-h). Files `a21/score_runs2_<arm>.json`.

## Step 6, LTX-2.5 I2V LoRA on the patient pool (2026-11-14/15): gate fail, step 6 closed

Design: README A21 "Step 6 design" (Preyansh: "do it"). Data: 882 pool clips -> 839 with exact-match Higgs audio, 754
retimed, **725 rendered** (real 45, s3 218, s3ov 217, v34 245; mostly 41-89 frames). Training: shipped `i2v_lora.yaml`,
2,000 steps, final checkpoint `a21/lora/train/checkpoints/step_02000`. Gate G5 on heldout30, prompt `semg3person ` + gate
prompt, LoRA strength 1.0.

| | readability (bar 0.372, real 0.231) | sharp (>= 0.7) | likeness | label yield | G5 |
|---|---|---|---|---|---|
| LTX-2.5 zero-shot | 0.314 | pass | pass | | PASS |
| **LTX-2.5 + patient LoRA** | **0.459** | 0.626 | spw 0.594 above band (max 0.587) | 29/30 | **FAIL** (no kill) |

- The LoRA makes the judge read the mouths worse (0.314 -> 0.459) and blurs them; frozen rule: fail closes step 6, no
  S100 generation, no `ltxL` arm.
- Possible reasons, not tested: 725 short clips with TTS audio retimed onto the patient's timings; 768 square crop of a
  phone frame (mouth small in frame); one fixed shipped recipe, no checkpoint picking by design.
- Fixes on the way: torchaudio needs FFmpeg shared libs (first run wrote no audio latents); preemptible h200 jobs resume
  from the latest checkpoint (`load_checkpoint`, full state). GPU time ~3 GPU-h (data, preprocess, train 1.9 h, gate
  0.4 h). Jobs 23040422, 23049103, 23196774, 23216460 (`a21/jobs.txt`).

## Step 6 exploratory sweep (2026-11-15): no lead, step 6 stays closed

Design: README A21 "Step 6 exploratory sweep" (exploratory: reopened after the frozen fail, picks by gate score).
G5 on heldout30, prompt prefix `semg3person `. Lead = G5 pass and readability below the zero-shot reference of the
same framing (full crop 0.314; 0.7 crop 0.434). Bar 0.372, real 0.231.

| run | readability | sharp (>= 0.7) | likeness | G5 |
|---|---|---|---|---|
| zero-shot, full crop (reference) | 0.314 | pass | pass | PASS |
| base LoRA step 500, w 1.0 | 0.562 | 0.635 | ok | FAIL |
| base LoRA step 1000, w 1.0 | 0.452 | 0.636 | spw above | FAIL |
| base LoRA step 2000, w 1.0 (step 6) | 0.459 | 0.626 | spw above | FAIL |
| base LoRA step 2000, w 0.5 | 0.346 | 0.699 | ok | FAIL (sharp) |
| lowlr (2e-5) step 1000 / 2000 | 0.502 / 0.447 | 0.758 / 0.691 | ok | FAIL |
| vidonly step 1000 / 2000 | **0.401** / 0.419 | 0.606 / 0.602 | ok | FAIL |
| r128ff step 1000 / 2000 | 0.461 / 0.469 | 0.580 / 0.589 | ok / spw above | FAIL |
| zero-shot, 0.7 crop (c70 reference) | 0.434 | 1.738 | range, speed below | FAIL |
| c70 step 1000 / 2000 | 0.901 / 0.690 | 1.805 / 1.805 | range below / ok | FAIL |

- Every LoRA makes the mouths less readable than no LoRA. Less LoRA is better (w 0.5 > w 1.0); more steps, lower lr,
  more capacity do not fix it. Dropping the TTS audio (vidonly) helps most (0.401) but stays above zero-shot and the bar;
  LoRAs also blur (sharp 0.58-0.64 except lowlr step 1000).
- A tighter crop hurts even zero-shot (0.434, mouth moves less) and its LoRA is far worse (0.69-0.90).
- Reading: fine-tuning on this pool (725 clips, TTS audio retimed to the patient) does not teach LTX-2.5 a more readable
  patient mouth under any tested setting. With step 3 already showing that readable LTX clips do not lower WER, there is
  no step-6 path left. GPU ~17.8 GPU-h for the sweep (preemptions included); jobs in `a21/jobs.txt` (sweepA / sweepB).

## ltxL screen: base LoRA step 2000 at strength 0.5 (2026-11-15/16): not promising, in-home wrong way

Design: README A21 "Screen of base LoRA step 2000 at strength 0.5" (deviation: fails G5 on sharpness, picked from the
sweep). 100 S100 sentences -> 97 label-verified clips, all with crops (`a21/man/ltxL.jsonl`). Seeds 1-5 in `a21/runs2/ltxL`.
Errors summed over seeds 1-5, WiSE 0.75, diff vs runs2 R [95 % CI]; zero-shot `ltx` arm (same sentences) for comparison.

| arm | in-home (R 598) | new-word oov (R 40) | open-vocab (R 136) | seen-phrase (R 5) | v34 test (R 120) |
|---|---|---|---|---|---|
| ltx, zero-shot LTX-2.5 (runs2) | +22 [-14, 59] | 0 [-12, 12] | +3 [-18, 24] | 0 | +10 [-6, 29] |
| **ltxL, LoRA s2000 w 0.5** | **+40 [-5, 87]** | +9 [-2, 21] | +5 [-7, 18] | 0 | -12 [-26, -1] |

- Primary set (in-home): +40, the wrong way and worse than zero-shot LTX clips (+22); not promising, not harm.
- v34: -12 with CI below 0, but above the -25 bar, so not promising; one set out of five, after picking the setting
  from 12 gates, so no follow-up on it alone. WiSE 1.0 shows no change anywhere (in-home +3 [-47, 52]).
- Conclusion: the patient LoRA does not turn LTX-2.5 clips into useful training data. Jobs 23300461-23300467 (~3.4 GPU-h).

## A22 pace test (2026-11-16/17): shorter clips speak faster but read worse, no training arm

Design: README A22 (one variable, clip length 0.232 x words + 1.7 s instead of 0.45 x words + 1.0 s; real gate clips fit; everything else as G5).
Job 23423110 (23398463 failed on a missing `prep.json`), 48 min on h100_tandon, output `a21/ltx_pace`. Same 30 heldout30 sentences, first frames, prompt, seeds.

| | readability (bar 0.372, real 0.231) | pooled WER | sharp (>= 0.7) | range / speed / spw (band 0.308-0.545 / 1.835-3.399 / 0.296-0.587; real 0.401 / 2.41 / 0.398) | label yield | G5 |
|---|---|---|---|---|---|---|
| LTX-2.5 zero-shot, old length rule (G5) | 0.314 | 32.7 % | 0.85 | 0.366 / 1.89 / 0.587 | 30/30 | PASS |
| **LTX-2.5, pace length rule** | **0.3722** | 38.5 % | 0.785 | 0.344 / 1.83 / 0.474 | 29/30 | **FAIL** (0.3722 > 0.372; speed 1.828 just under the band) |

- Speech is faster as intended (spw 0.587 -> 0.474, real 0.398), but readability is worse (0.314 -> 0.372, at the bar) and sharpness drops (0.85 -> 0.785).
- One run, one seed per sentence, 29 vs 30 judged clips: the 0.06 readability gap is not tested for noise. Frozen rule: lead = G5 pass and readability <= 0.314; not met, so no S100 generation and no training arm.

## A23 two more pace tests (2026-11-17/18): real pace only by forcing length, and it costs readability; prompt wording does not speed it up

Design: README A23. One variable each versus G5. Jobs 23438098 (A23a) and 23438099 (A23b), ~50 min each on h100_tandon; outputs `a21/ltx_active`, `a21/ltx_fast`.

| run | readability (bar 0.372, real 0.231) | pooled WER | sharp (>= 0.7) | range / speed / spw (band 0.308-0.545 / 1.835-3.399 / 0.296-0.587; real 0.401 / 2.41 / 0.398) | label yield | G5 |
|---|---|---|---|---|---|---|
| G5, old length rule (zero-shot) | 0.314 | 32.7 % | 0.85 | 0.366 / 1.89 / 0.587 | 30/30 | PASS |
| A22, length 0.232n + 1.7 | 0.3722 | 38.5 % | 0.785 | 0.344 / 1.83 / 0.474 | 29/30 | FAIL |
| **A23a, length 0.276n + 0.69 (active span)** | **0.557** | 57.8 % | 0.726 | 0.292 / 1.89 / **0.390** | 29/30 | FAIL (readability, range below band) |
| **A23b, prompt "fast, brisk pace", old length** | **0.355** | 34.9 % | 1.324 | 0.362 / 1.87 / **0.594** | 29/30 | FAIL (spw 0.594 just above band 0.587) |

- A23a reaches real pace (spw 0.390 vs real 0.398) but the mouths read much worse (0.557) and open less (range 0.292, below the band).
- A23b: the prompt wording did not speed LTX up (spw 0.594, slightly slower than G5's 0.587). Readability 0.355 passes the bar but is above 0.314 (not a lead). Sharpness jumps to 1.32; not investigated.
- Across the length series (3,182 / 2,582 / 2,086 frames): spw 0.587 / 0.474 / 0.390, readability 0.314 / 0.372 / 0.557. Speed is bought with readability. No lead; no training arm.
- One run, one seed per sentence, 29 judged clips each; gaps are not tested for noise.
