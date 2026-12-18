# semg3 synthetic video — Phase 0 audit (2026-11-06)

Written by the Phase 0 audit run. CPU only (torch login node, `nice`, ~5 min). Read-only on /scratch/th3482.
Script: `/scratch/pa2753/synvid/audit.py` (env `/scratch/pa2753/envs/pdis`, opencv 4.9; no mediapipe in any env),
raw numbers: `/scratch/pa2753/synvid/audit_raw.json`.

**Verdict: no stop condition fires.** Raw full-frame video exists for 240/240 s3_train rows (100%).

## 0.1 semg3 roles

Dir: `/scratch/th3482/Dysarthric_ASR/data/patients/splits/LATEST_combined/roles/` (all entries are symlinks).

| role | rows | links to split |
|---|---|---|
| s3_train | 240 | w50s350_v1 |
| s3_val | 30 | w50s350_v1 |
| s3_test | 30 | w50s350_v1 |
| s3_oov | 50 | w50s350_v1 |
| s3_rainbow | 6 | w50s350_v1 |
| s3ov_train | 262 | openvocab_v33_v1 |
| s3ov_val | **35 (exists)** | openvocab_v33_v1 |
| s3ov_test | 53 | openvocab_v33_v1 |
| s3cd_{train,val,test,oov,rainbow} | 240/30/30/50/6 | w50s350_v1_s3clickduck_v4 (same takes, audio click-ducked) |
| s3cm_{train,val,test,oov,rainbow} | 240/30/30/50/6 | w50s350_v1_s3clickmute_v2 (same takes, audio click-muted) |

All expected counts match. The "rainbow" role is named `s3_rainbow`. s3cd/s3cm are audio variants of the same
takes (same take_id, frame_count, text), not extra video.

Example row keys (s3_train): `audio_path, dataset_name, domain, frame_count, position, raw_sentence, rel_path, split,
take_id, token_ids, transcript, video_path`. s3ov rows add `category, group, v33_block`.
Example: `take_id p001_112022`, `transcript "Yes turn it on"`, `frame_count 87`,
`video_path .../w50s350_v1/semg3_2026-10-15_w50s350_retinaface/semg3_2026-10-15_w50s350_retinaface_video_seg24s/all/p001_112022.mp4`.

## 0.2 Crops and raw video

**(a) Mouth crops used for training.** `video_path` →
`/scratch/th3482/Dysarthric_ASR/data/patients/semg3/sessions/2026-10-15_w50s350/processed/v1/semg3_2026-10-15_w50s350_retinaface/semg3_2026-10-15_w50s350_retinaface_video_seg24s/all/<take_id>.mp4`
(the split dir entry is a symlink into the session's `processed/v1`). 240/240 exist.
Pipeline (from `data/patients/README.md`, SESSION.md and `processed/v1/.code_commit_*`): ffmpeg → 25 fps H.264;
Auto-AVSR preparation code with the **ibug RetinaFace** detector (+ its landmark-based mouth ROI) → **96×96 mouth ROI
mp4** (models random/center-crop 88×88); audio 16 kHz mono; text upper-cased, `, . ? !` removed; unigram5000 ids.
Script: `preprocess_session.py`, commit **bb87176** (worktree_semg_prep2), in Tianyu's home repo
`/home/th3482/auto-avsr` (branch semg-oct1). **Not readable by us** (/home/th3482 is permission-denied). Closest
readable relatives: `/scratch/th3482/Dysarthric_ASR/code_snapshots/streaming_h100_707c183/preprocess_patient*.py`
and `preparation/detectors/retinaface/`, and our own repo's `preparation/` + `preprocess_patient.py` (same Auto-AVSR
code). RetinaFace was chosen over MediaPipe in 2025-10 (zero-shot lip reading 17.1 vs 20.0 %). Phase 3 step 7 must
reproduce this: RetinaFace, not MediaPipe (plan 1.3/USR default says MediaPipe; note the mismatch).

**(b) Full-frame raw video.**
- Originals: `/scratch/th3482/Dysarthric_ASR/data/patients/semg3/sessions/2026-10-15_w50s350/raw/<sentence>_<pos>-350_repeat1_<date>_<time>.mp4`,
  mapped from take_id via `manifest.jsonl` (`raw_mp4`). **1920×1080 landscape, ~30 fps variable** (per-clip
  29.2–30.1 fps; NOT 25 fps), H.264 + AAC, with JSON sidecar.
- 25 fps full-frame copies: `.../processed/v1/_normalized_25p/<take_id>.mp4`, **1920×1080, 25.0 fps**, frame count
  identical to the crop for 240/240 rows. These are the natural template source (frame-aligned with the crops and
  the labels; no resampling needed).
- Raw vs crop duration differ by > 0.2 s for 0/240 rows (no trimming between raw and crop).

**(c) Coverage.** s3_train: manifest entry 240/240, raw mp4 240/240 (100%), `_normalized_25p` 240/240.
→ stop condition (< 90%) does not fire.
Also checked s3ov_train: 262/262 (8 raws carry a `_redo` filename suffix; no manifest.jsonl in that session, mapped
by position+time), `_normalized_25p` 262/262, same 1920×1080 ~30 fps.

## 0.3 Real s3_train clips

Durations from `frame_count / 25`, all 240 rows (words by score_shared normalisation):

| stat | min | p10 | p25 | median | mean | p75 | p90 | max |
|---|---|---|---|---|---|---|---|---|
| duration (s) | 2.36 | 2.84 | 3.04 | 3.24 | 3.26 | 3.48 | 3.68 | 4.60 |
| words / clip | 3 | 4 | 5 | 6 | 5.74 | 7 | 7 | 8 |
| total sec / word | 0.415 | 0.473 | 0.509 | 0.567 | 0.584 | 0.640 | 0.740 | 1.053 |

Clips are short: max 4.6 s. Template length rule (3.2 step 5, template ≥ driving audio) means driving clips longer
than ~4.6 s (padded) have no long-enough template → ping-pong needed for longer LibriSpeech sentences (12 words at
~0.38 s/word ≈ 4.6 s + padding). Worth deciding in Phase 2 (cap sentence length, or accept ping-pong).

**Active speaking span — landmark (lip-aperture) method: SKIPPED**, mediapipe is not installed in any env on torch
(checked /scratch/pa2753/envs/* and th3482's env dirs); not installed per the no-large-packages rule.
**Proxy instead (all 240 rows, label: approximate):** mean absolute frame difference on the central mouth region of
the 96×96 crops, 5-frame smoothed, active = above p10 + 0.3·(p95 − p10), span = first to last active frame.

| proxy stat | p10 | p25 | median | mean | p75 | p90 |
|---|---|---|---|---|---|---|
| active span (s) | 1.64 | 1.88 | 2.16 | 2.14 | 2.40 | 2.64 |
| active sec / word | 0.297 | 0.331 | **0.376** | 0.381 | 0.424 | 0.470 |
| lead-in before activity (s) | 0.08 | 0.08 | 0.20 | 0.27 | 0.40 | 0.56 |
| tail after activity (s) | 0.68 | 0.80 | 0.88 | 0.88 | 1.00 | 1.12 |

Lead-in is shorter than the plan's 0.3–0.6 s padding assumption (median 0.2 s); the tail is longer (~0.9 s). For
Phase 2/3 the rate target should be re-measured with the same landmark method on real and synthetic clips (plan
3.4 requires that); these proxy values are not for the gate.

**Face size (30 random s3_train raw clips, seed 0, 5 frames each, OpenCV Haar frontal-face box):** detected 30/30;
box height median **472 px** (range 458–500) in 1080p, face centred near x≈1050, y≈450–540. Haar boxes run roughly
brow-to-chin, so the full head is larger. Faces are large and stable: well above the 256 px (MuseTalk) and near the
512 px (LatentSync 1.6) face crops the generators use. Small-face blur is not a concern.

## 0.4 Word counts and Tianyu's numbers as word errors

Words by `score_shared.norm` (hyphen = space).

| set | rows | words |
|---|---|---|
| s3_train | 240 | 1378 |
| s3_val | 30 | 182 |
| s3_test (test30) | 30 | 169 |
| s3_oov (OOV50) | 50 | **228** |
| s3ov_train | 262 | 1591 |
| s3ov_val | 35 | 206 |
| s3ov_test | 53 | 341 |
| s3_rainbow | 6 | 98 |

| Tianyu bar | WER | words | ≈ word errors |
|---|---|---|---|
| test30 offline | 0.59 % | 169 | 1.0 |
| OOV50 offline | 4.24 % | 228 | 9.7 |
| s3ov_test offline (both sets) | 6.7 % | 341 | 22.8 |
| s3ov_test offline soup / both+old | 7.61 / 6.94 % | 341 | 26.0 / 23.7 |
| rainbow offline | 11.90 % | 98 | 11.7 |
| streaming 1.28 s: test30 / OOV50 / s3ov_test | 1.97 / 5.12 / 10.21 % | 169 / 228 / 341 | 3.3 / 11.7 / 34.8 |
| streaming 0.64 s: OOV50 / s3ov_test | 6.73 / 11.4 % | 228 / 341 | 15.3 / 38.9 |

(Non-integer counts mean Tianyu's figures are seed means or rounded.) OOV50 has 228 words, not "about 280" as plan
section 1 says: 4.24 % is about 10 wrong words, so offline headroom is even smaller than the plan assumed.

## Notes for later phases
- s3ov_val exists (35 rows, 206 words) → plan 3.5 checkpoint selection pools s3_val + s3ov_val.
- s3ov sentences are lines 1–350 of the 10,000-line `open-vocab-v3.3` sentence set (SESSION.md). Plan 3.3 says
  Tianyu's 10k corpus is not used unless s3ov sentences were not drawn from it: they were, so it stays excluded.
  SESSION.md also notes 46 exact + ~8 near duplicates with the semg2 oct16 open-vocab sentences, and line 155
  "I want a drink of water." (s3ov train) is near the s3 test sentence "I want to drink more water".
- Crop pipeline for synthetic clips must use RetinaFace (ibug) + Auto-AVSR mouth ROI 96×96 at 25 fps; the exact
  `preprocess_session.py` is not readable; reproduce from the Auto-AVSR `preparation/` code and verify by re-cropping a
  few real `_normalized_25p` clips and comparing to Tianyu's crops pixel-wise before Phase 3.
- Use `_normalized_25p` (25 fps full frame) as templates, not the ~30 fps VFR raws.
