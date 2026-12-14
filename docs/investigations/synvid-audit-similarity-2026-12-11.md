# semg3 synthetic video: audit, similarity metric, directions (2026-12-11)

Scope: read-only audit of PLAN.md sections 7 to 7.31, the `asr_aug/synvid/` metric, judge and generator code, and the two
earlier literature reviews; 12 web searches; 13 papers re-read in HTML or abstract by a fetch agent (status per paper in
section 6). Nothing was run, no code was changed. One reviewer, not a systematic review.

Goal this report serves (Preyansh, 2026-12-11): synthetic semg3 video whose distribution is as close as possible to the real
data, judged by a similarity metric and **not by WER**. Whether similar video later lowers WER is a separate question.

## 1. Summary

1. **The project has no distribution-similarity metric.** No FVD, MMD, classifier two-sample test, precision / recall or
   embedding distance exists in `asr_aug/synvid`, `docs/investigations` or PLAN.md. "Goal 1, accurate video" (PLAN 7.16) is
   measured by judge WER, 3 to 5 scalars from one mouth-opening regressor, a sharpness ratio and camera-motion medians,
   all compared as means or medians.
2. **WER kept choosing the generator** after the 2026-11-22 meeting asked for the opposite. C4, V7 and S8c were all picked
   or judged on readability. V7 won the pick and was later found to open the mouth 1.25 to 1.36x wider than the patient,
   while C4 matched the patient's opening (PLAN 7.31.2). The WER rule preferred the less patient-like clip.
3. **The largest measured gaps are timing gaps and they are still open**: seconds per word 0.55-0.61 vs 0.39 real, speech
   onset ~0.6 s vs 0.04 s, trailing silence 0.04-0.3 s vs ~0.8 s. Recipes that fixed timing (V5, K3, endsil, retime) were
   closed because WER got worse.
4. **Proposed**: a factorised similarity scorecard (section 4), validated on known cases, then used to re-rank the ~18
   recipes whose clips already exist. No new generation is needed for that first step.
5. Since the goal split on 2026-11-25, almost all compute went to WER arms (all null or harm) on a generator with the gaps
   in item 3.

## 2. Issues and fixes

### 2.1 How "similar to real" is measured today

| # | issue | where | fix |
|---|---|---|---|
| 1 | Readability WER is the pick rule. "lowest J mean on B70; ties by ApNet speed" | `asr_aug/synvid/a22/b22.py:11`; PLAN 7.11, 7.13, 7.22.9, 7.26.3 | pick by the section 4 scorecard; report WER as a side column only |
| 2 | Readability below real does not mean closer to real. G0 read 0.142 vs real 0.231 while blurry and slow (PLAN 7.1); retiming to real pace raised WER 0.314 -> 0.371 (7.7) | PLAN 7.1, 7.7, 7.11 caveat (b) | same as 1 |
| 3 | ApNet, the mouth-opening regressor behind every articulation number, was trained and validated on real frames only. Its error on generated frames is unknown | `asr_aug/synvid/t2m2/g4.py:70-95` (val r at line 92) | compare ApNet with MediaPipe / FAN landmarks on the raw 768 generated frames for ~50 clips; report correlation and bias |
| 4 | Articulation is one number per frame (inner-lip aperture). Lip width, rounding, jaw and teeth / tongue visibility are not measured | `g4.py:103-109` | multi-dimensional lip features from landmarks on raw frames |
| 5 | "speed" is the 95th percentile of aperture velocity, so amplitude and pace are mixed. V7 "matched real speed" (2.50 vs 2.56) because wider opening offset a 1.58x slower pace | `g4.py:108`, `a31/artic.py:57`; PLAN 7.31.2 | amplitude-normalised velocity; compare whole velocity distributions |
| 6 | "matches" = CI includes 0 and difference under 10 %. That is absence of a detected difference, not shown equivalence | `a31/artic.py:97` | equivalence test (TOST) with a margin taken from the real-vs-real floor |
| 7 | The activity threshold (0.25 x p95 of real velocity, from one 300-clip sample) is applied unchanged to generated clips. Lead, active span and s / word depend on it; sensitivity never checked | `g4.py:122`, `a31/artic.py:48`, `a24/pace13.py:20` | sweep 0.15 to 0.35 and report how lead / active / spw move |
| 8 | Sharpness (Laplacian variance of the devcrop) tracks face scale, not blur (PLAN 7.6 item 4). It is still in the 7.13 / 7.20 "better" rule and in every V table | `g4.py:40`; PLAN 7.13, 7.20 | remove from rules; use sharpness of a fixed-scale ROI |
| 9 | No real-vs-real noise floor. We never measured how far two sets of real clips are from each other, so "gap to real" has no unit | every gate | split-half of real clips; repeat takes of one sentence where the pool has them |
| 10 | heldout30 reference mismatch: all 30 first frames are MacBook, the real reference is 17 MacBook / 13 iPhone. Device difference is mixed into the generator gap. conf40 (MacBook only) is clean | PLAN 7.1 | per-device references |
| 11 | The target distribution is not defined. Gates compare with MacBook / iPhone read speech; the downstream target is handheld in-home video (jitter 3.6x MacBook, mouth 238 px vs 96-160 synthetic) | PLAN 7.16, 7.31.3 | name the targets and score against each separately |
| 12 | Frame-0 softness (sharpness 51 -> 38), a soft first 10 % and a 23 % face zoom were measured on zero-shot clips only | PLAN 7.6 item 3 | re-measure on C4 and V7 |
| 13 | Judge and fine-tuned reader are the same USR 2.0 family, so gate-picked recipes carry selection bias | PLAN 7.31.7 item 3 | features from a second, unrelated model in the scorecard (section 4, F1 / F5) |

### 2.2 Gaps between synthetic and real that our own records already show

| property | real | synthetic, best recipes | status |
|---|---|---|---|
| pace, s per word | 0.39 | C4 0.55-0.57, V7 0.60-0.61 | "Not fixed" (PLAN 7.15) |
| speech onset in the soundtrack | 0.04 s | ~0.6 s | open (7.13 P1) |
| trailing silence | 0.76-0.84 s | 0.04-0.3 s | fixed by the end guide, closed on WER (7.16) |
| mouth opening (p95) | 0.422 | V7 0.569 (1.35x); C4 1.00x | open (7.31.2) |
| movement speed in speech | 2.56 | C4 0.78x; V7 0.98x (see row 5 above) | open |
| mouth width in pixels | 238 in-home | V7 96, C2 160 | open; LTX output is 768 px (7.31.3) |
| camera jitter (mouth widths / frame) | 0.042 in-home | 0.021-0.025 | post-hoc transfer exists (H1) |
| clip length | varies per take | fixed rule `0.45 * words + 1 s` | open |
| J WER (context only) | 0.076 | V7 0.165, C4 0.207 | not a similarity measure |

Recipes closed on WER that moved these properties toward real: V5 DurationHead (spw 0.429, speed 2.01), K3 (spw 0.395),
endsil 0.6 (tail 1.08 s, spw 0.359, speed_act 2.17), post-hoc retime (spw 0.398). Under the new goal they need re-scoring.

### 2.3 Generation pipeline

1. **Labels are checked on the generated audio, not the lips.** A clip is kept if Whisper transcribes the generated
   soundtrack exactly (PLAN 7.14 item 3). Lip-to-audio sync is never measured; `pace13` saw the mouth move 0.2-0.5 s before
   the voice (7.13 P1). The check drops 12.4 % of sentences (1,051 of 1,200 kept, 7.22.10), which selects for sentences the
   audio branch renders cleanly. Fix: add a sync / offset measure; report what the dropped 12.4 % look like.
2. **LoRA framing mismatch.** S8b was trained on crops with the true mouth at y 0.84 (v34) and 1.15 (real, below the
   frame) and is used on frames with the mouth at y 0.61 (PLAN 7.25). The P5 pool (3,800 sentences, ~150 GPU-h, running)
   still uses S8b "so the pool merges" (7.31.8). S8c, the crop-fixed LoRA, was compared with S8b only on J WER
   (-0.021 [-0.059, +0.018], 7.26.3). Fix: compare S8b and S8c on the scorecard before generating more.
3. **`settings.json` can be stale.** `asr_aug/synvid/a24/ltx_run.py:50-51` writes it only if the file does not exist, so a
   reused run directory keeps the first run's settings. C1O's rule "settings.json must equal C4's" (7.25) relies on it.
   Fix: write per-invocation settings, or fail when they differ.
4. **One seed per sentence** in training pools, while seed noise on readability is SD 0.09 (7.9). Not a bug; it means
   pool-level statistics need the pool, not a few clips.

### 2.4 Experiment design

1. **Compute went to goal 2.** After PLAN 7.16 split the goals, the runs were 7.22 D (20 trainings), 7.24 (16+ arms),
   7.26b (48 trainings), 7.27 C2, 7.29, 7.30 plan, 7.31 LX / LH / P5 / LP. All read no change or harm. Goal-1 work after
   2026-11-26 is 7.31.2 (articulation, CPU) and 7.31.3 (handheld, CPU).
2. **P5 was launched against its own stop reason.** Stage A gave B_D30_1k2_3k - B_T0_3k +15 with CI lower > 0, which
   7.24a named as a reason to stop stage B; 7.31.8 records this and runs anyway on request.
3. **Resolution limit.** 193 in-home clips and seed noise of ~13 errors hide effects under ~10 errors (7.22.14). Replication
   is "only on help", so harm readings are single runs.
4. **Post-hoc changes and late-caught bugs**, all labelled in PLAN: gate B amended after the result (7.28b); dose ladder run
   "by the letter" (7.14b); W1 evaluated lam 0.05 / 0.03 instead of 0.5 / 0.3; R harm label wrong in the readout (7.24.9).
5. **Spearman with random tie-breaks.** `asr_aug/synvid/a22/b22.py:109` ranks with a random jitter instead of average
   ranks. Per-clip WER has many ties at 0 and 1, so the quoted stock-vs-J 0.72 is noisy. Fix: average ranks.

### 2.5 Repository and plan

1. **Untracked experiment code**: `asr_aug/synvid/a26/`, `a27/`, `a28/`, `a29/`, `a31/`, `a24x/code/`, `a22/c1o*`.
   `PLAN.md` and `a22/b22.py` are modified, `a24x/l1.py` is deleted. Cluster copies are kept in step by hand. Fix: commit
   (no patient media, per the no-audio / no-frames rule).
2. **PLAN.md is 4,048 lines** with results, launch logs and incident notes interleaved. Sections are out of order (7.26.3
   before 7.26.2; 7.31.8b after 7.31.10) and "7.27a" names two different amendments. Fix: a one-page status table
   (experiment, question, verdict, pointer); launch logs moved next to each experiment's code.
3. **Fragile dependencies**: hard-coded paths into another user's scratch (`asr_aug/synvid/a31/d/d_decode.py:36-37`); the
   Whisper cache was deleted in a cleanup and broke nine gate jobs (7.31.8c). Fix: list required external paths in one
   file and check them at job start.

## 3. Literature: how others measure "generated matches real"

Numbers below were re-read in the paper HTML unless marked "abstract".

**Video distribution metrics**
- FVD is biased toward per-frame quality over temporal realism because its I3D features come from a supervised,
  content-biased classifier; self-supervised VideoMAE-v2 features reduce the bias (Ge et al., CVPR 2024, 2404.12391).
- JEDi replaces FVD with V-JEPA features and MMD with a polynomial kernel. It lists three FVD problems: non-Gaussian I3D
  features, insensitivity to temporal distortion, impractical sample sizes. FVD needed 4,350-4,700 videos to converge,
  JEDi 700-800 (2410.05203, ICLR 2025).
- FVMD tracks keypoints, builds velocity and acceleration histograms and compares them by Fréchet distance; Pearson with
  human scores 0.85 vs 0.67 for FVD on its TikTok set (2407.16124).
- CMMD (CLIP features + MMD with RBF kernel) is an unbiased, sample-efficient estimator with no Gaussian assumption
  (2401.09603, abstract).

**Factorised distribution scores (speech analogue)**
- TTSDS2 scores synthetic speech per factor (generic, speaker, prosody, intelligibility) as
  `100 * W2_noise / (W2_real + W2_noise)`, the 2-Wasserstein distance to real speech against the distance to a noise
  anchor; factors are averaged. 50-100 samples are stated as sufficient. It is the only one of 16 metrics with Spearman
  >= 0.50 against human ratings in every domain, mean 0.67 (2506.19441).

**Fidelity vs diversity, and two-sample tests**
- Classifier two-sample test: train a real-vs-generated classifier; held-out accuracy near chance means the distributions
  match (Lopez-Paz and Oquab, 1610.06545, abstract).
- Improved precision / recall (1904.06991, search summary only); density and coverage fix their sensitivity to outliers
  (Naeem et al., 2002.09797).
- alpha-precision, beta-recall and authenticity add a test for copying the training data (Alaa et al., 2102.08921).

**Talking-head evaluation**
- SyncNet LSE-C / LSE-D are unstable and sensitive to affine shifts; three AV-HuBERT-feature metrics are proposed, one of
  them visual-only (generated lips vs ground-truth lips, no audio) (Yaman et al., 2405.04327).
- THEval: 8 metrics in 3 groups; "Lip Dynamics" from pairwise distances of 40 lip landmarks over time, "Silent Lip
  Stability" from lip-distance deviation in silent segments; Spearman 0.870 with human ratings (2511.04520).
- PVSync scores timing offset and phoneme-level articulation; rank agreement with humans 0.83 vs 0.34 for LSE-C on 13
  models (2610.09223, abstract).
- AUE-L (lower-face action-unit error) is used to assess "the similarity of individual talking motions" (2506.22044).

**Closest analogue to our V7 result**
- Zero-shot cloning of dysarthric speech with F5-TTS shows "a strong bias toward speech intelligibility over speaker and
  prosody preservation" on TORGO (2508.05102). Our articulation prompt did the same to the mouth.

**Already verified in `lit-review-synvid-downstream-2026-11-28.md`, still relevant**
- FID correlates 0.16 with downstream classifier accuracy (1905.10887): similarity and usefulness are separate claims.
- For TTS data selection, a medium band of a real-vs-synthetic classifier score was the best subset (2306.00998).

**What the literature does not give us**
- No paper found that measures speaker-specific lip-motion similarity for one patient, and none that validates a
  distribution metric on 96x96 mouth crops. The articulation factor below is our own construction and needs the
  validation step in 4.3.
- Sample sizes: JEDi's 700-800 is above our paired set (69 sentences x 3 seeds per recipe) and near our pools (1,051 to
  3,800) and real sets (~900 pool clips, 193 in-home). On B70 the feature-space distances need permutation tests and the
  real-vs-real floor to be readable.

## 4. Proposed similarity metric (design only; nothing built)

Pre-registered 2026-12-12 as PLAN.md 8.1 (stage 1 factors F1 low-level, F2, F3, F4, F6, F7; rules frozen there). Where 8.1
differs from this section, 8.1 holds: F2 / F3 use devcrop landmarks instead of ApNet, the headline uses the stock encoder only,
and the "known order" check in 4.3 item 2 is descriptive, because that order came from J WER.

### 4.1 Rules
1. Reference = real patient clips, one reference per target: read speech MacBook, read speech iPhone, in-home.
2. Every distance is reported in units of the **real-vs-real floor** (split-half of the reference) and against a **far
   anchor** (two-stage zero-shot LTX), in the TTSDS2 form `100 * d_far / (d_real + d_far)`.
3. Small-sample statistics: MMD, energy distance or 1-D Wasserstein, with permutation tests and a sentence bootstrap. No
   Fréchet distance on I3D features.
4. Lip readers are used only as feature extractors. WER does not enter the score.
5. Two views: paired (same sentence, B70) and unpaired (pool vs real pool).

### 4.2 Factors

| factor | what is compared | distance |
|---|---|---|
| F1 appearance | DINOv2 / CLIP features of the mouth crop; brightness, contrast, fixed-scale sharpness, mouth pixels | MMD; Wasserstein per scalar |
| F2 articulation | landmark series (aperture, width, rounding, jaw): amplitude, velocity and acceleration distributions; 1-10 Hz modulation spectrum; mean mouth shape per viseme from the existing forced alignments (`asr_aug/synvid/align_words.py`, `t2m2/align_npz.py`) | Wasserstein / MMD; paired DTW relative to real-vs-real DTW |
| F3 timing | onset, active span, trailing silence, s per word, word-duration and pause distributions | Wasserstein |
| F4 reader space | frozen USR 2.0 encoder embeddings (stock and J), per frame and per clip | classifier two-sample AUC (linear probe, split by sentence); MMD; density / coverage |
| F5 generic video | V-JEPA or VideoMAE-v2 features of the mouth-crop video | MMD (JEDi form) |
| F6 capture | jitter, drift, roll, scale, framing (already computed by `asr_aug/synvid/a31/handheld.py`) | Wasserstein against the chosen target |
| F7 copying | nearest-neighbour distance of each synthetic clip to the LoRA training clips | authenticity rate |

Headline: **classifier two-sample AUC in reader space** (0.5 = cannot be told from real) plus the factor table.
Known weakness: one trivial artefact (codec, soft first frames) can give AUC 1.0 for every recipe. Then the MMD magnitudes
rank the recipes and the factor table names the artefact.

### 4.3 Validation before use (criteria fixed before running)
1. Real split-half scores at the floor in every factor.
2. The known order is recovered: real < C4 / V7 < K1a < two-stage zero-shot < MOVA / Wan.
3. Known manipulations show up in the right factor: 1.46x retime in F3; the blur and stutter probes of 7.31.7 in F1 / F5;
   V7's wider opening vs C4 in F2.
A factor that fails its check is dropped or repaired before it is used to rank anything.

### 4.4 First use: re-rank what is on disk
Clips already exist for: real, zs2, k1a, c4, v4, v7, c4home / R / O, s8c, c4x, s8cx (B70, 3 seeds each), V5, K3, endsil
0.6 / 1.0, retimed C4, and the pools x1200_v7, C2, C2X, hh. Output: similarity rank of ~18 recipes per target, and the
list of recipes where it disagrees with the J-WER rank. No generation; feature extraction and CPU statistics only.

## 5. Directions (ranked; each judged by the scorecard)

1. **Re-rank existing recipes** (4.4). Cheapest and decides everything after it. Expected: a C4-type recipe with duration
   control is closer to real than V7.
2. **Fix timing at the source.** It is the largest measured gap. Candidates: DurationHead with the LoRA (tested for WER
   only, 7.13 V5); a weaker or later end guide (left open in 7.16); audio-conditioned generation with the patient LoRA
   (audio-driven LTX was killed zero-shot only, before any LoRA existed).
3. **Train the LoRA for similarity.** Corrected crops (S8c), training framing equal to inference framing, a device token
   instead of dropping MacBook clips, first-frame probability below 1; checkpoint and strength chosen on the scorecard.
4. **Post-hoc alignment on CPU.** Onset trim, tail padding, pace resampled to the real pace distribution rather than one
   factor, photometric and codec matching, camera-motion transfer (H1 code exists), mouth-centred generation to raise
   mouth pixels.
5. **Classifier-guided selection or weighting.** Use the F4 real-vs-synthetic score to filter or weight clips (medium
   band, 2306.00998). A distribution-matching loss on the LoRA is the costly version.

Not proposed: from-scratch generators (ruled out 2026-11-22). Re-lip-syncing real patient clips (LatentSync, KeySync) was
killed on WER; it could be re-scored in 4.4 if their clips still exist, but is not recommended as a direction yet.

## 6. Verification log

| claim | source | status |
|---|---|---|
| JEDi = V-JEPA + MMD polynomial; 16 % samples; 34 % human alignment; FVD 4,350-4,700 vs JEDi 700-800 videos | 2410.05203 | HTML re-read |
| FVD content bias; VideoMAE-v2 features less biased | 2404.12391 | HTML re-read; no stated sample count |
| FVMD keypoint velocity / acceleration histograms; Pearson 0.85 vs FVD 0.67 | 2407.16124 | HTML re-read (Figure 1 only; Table 2 not used) |
| TTSDS2 formula, 4 factors, 50-100 samples, 16 metrics, mean 0.67 | 2506.19441 | HTML re-read; one domain is exactly 0.50 |
| alpha-precision, beta-recall, authenticity | 2102.08921 | HTML re-read |
| density / coverage; precision-recall outlier weakness | 2002.09797 | HTML re-read |
| classifier two-sample test | 1610.06545 | abstract |
| CMMD = CLIP + MMD RBF, unbiased, sample-efficient | 2401.09603 | abstract |
| AV-HuBERT sync metrics, visual-only variant, SyncNet criticism | 2405.04327 | HTML re-read |
| THEval 8 metrics, Spearman 0.870 | 2511.04520 | HTML re-read |
| PVSync 0.83 vs 0.34, AUC 0.91 | 2610.09223 | abstract |
| AUE-L definition | 2506.22044 | HTML re-read |
| F5-TTS intelligibility bias on TORGO | 2508.05102 | HTML re-read |
| improved precision / recall | 1904.06991 | search summary only |
| 1905.10887, 2306.00998, 2612.05183 | earlier review, PLAN 7.31.7 | verified there, not re-opened |

All project numbers are quoted from PLAN.md sections named in the text; none was recomputed.

## 7. Open choices

1. Target distribution: read-speech pool per device and in-home, reported separately (default), or one of them.
2. A blind human real-vs-synthetic check on the cluster: optional, not planned.
3. Running P5 / LP / D30_5k_3k jobs: let them finish; no new WER arm until a recipe passes the scorecard (default).

## References

- Ge et al., On the Content Bias in Fréchet Video Distance. https://arxiv.org/abs/2404.12391
- Luo et al., Beyond FVD (JEDi). https://arxiv.org/abs/2410.05203
- Liu et al., Fréchet Video Motion Distance. https://arxiv.org/abs/2407.16124
- Jayasumana et al., Rethinking FID (CMMD). https://arxiv.org/abs/2401.09603
- Minixhofer et al., TTSDS2. https://arxiv.org/abs/2506.19441 ; TTSDS. https://arxiv.org/abs/2407.12707
- Lopez-Paz and Oquab, Revisiting Classifier Two-Sample Tests. https://arxiv.org/abs/1610.06545
- Kynkäänniemi et al., Improved Precision and Recall. https://arxiv.org/abs/1904.06991
- Naeem et al., Reliable Fidelity and Diversity Metrics. https://arxiv.org/abs/2002.09797
- Alaa et al., How Faithful is your Synthetic Data? https://arxiv.org/abs/2102.08921
- Yaman et al., Audio-Visual Speech Representation Expert. https://arxiv.org/abs/2405.04327
- Quignon et al., THEval. https://arxiv.org/abs/2511.04520
- PVSync. https://arxiv.org/abs/2610.09223
- FIAG, Few-Shot Identity Adaptation for 3D Talking Heads. https://arxiv.org/abs/2506.22044
- Fairness in Dysarthric Speech Synthesis (F5-TTS). https://arxiv.org/abs/2508.05102
