# Text-to-mouth step 1: splice test (README A11), 2026-11-09

Unit selection from real s3_train 96x96 mouth crops (216 inventory clips, 24 held out): 50 words, 255 diphone types.
Judges: zero-shot USR 2.0 Huge (gate) and Tianyu's v1.8 semg3 model (descriptive; model alone, beam 10, ctc 0.1, no LM).
v1.8 is not Tianyu's Table A model (0.59 / 4.24); that checkpoint is in his run folders, which pa2753 cannot read.
v1.8 trained on all 240 s3_train clips, so its set (a) numbers are optimistic (it saw these sentences and clips).

## Gate G3 (frozen in A11)
Real s3_train per-clip p10..p90: aperture range 0.175..0.283, speed 0.81..1.43, active sec/word 0.303..0.505.

| set | n | in-vocab words | validity (>=0.98) | Huge readability (<=0.372) | Huge WER-0 | sharpness (>=0.7) | range | speed | sec/word | likeness | v1.8 pooled / capped | G3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a (24 held-out sentences) | 24 | 1.00 | 1.00 | 0.473 | 0.12 | 0.88 | 0.197 | 1.11 | 0.341 | ok | 27.7% / 0.291 | FAIL |
| b (100 D2 sentences) | 100 | 0.27 | 0.82 | 0.909 | 0.01 | 0.89 | 0.198 | 1.09 | 0.338 | ok | 116.0% / 0.893 (84 built) | FAIL |
| real held-out clips | 24 | - | 1.00 | 0.123 | 0.67 | 0.98 | 0.209 | 1.09 | 0.407 | ok | 1.5% / 0.014 | PASS |

G3 (set b): FAIL on validity (18 sentences need sounds absent from the 50-word inventory, mostly SH/JH/CH, or words not
in CMUdict) and readability. Stop rule (set a > 0.6): does not fire.

## All arms, both judges (mean capped WER)
| arm | Huge | v1.8 | real reference (Huge / v1.8) |
|---|---|---|---|
| D2 LatentSync zero-shot | 0.871 | 0.875 | s3ov_train 0.222 (gate ref); s3_val -/0.000, s3ov_val -/0.135 |
| D2 KeySync | 0.995 | 0.994 | same |
| D2 G-LSft | 0.839 | 0.863 | same |
| 3b.1a normal-rate audio | 0.883 | 0.875 | same |
| 3b.1b normal rate + silence | 0.925 | 0.920 | same |
| 3b.2 own sentence (90) | 0.433 | 0.243 | same 90 real templates 0.068 / - |
| t2m splice, set b (100 D2 sentences) | 0.909 | 0.893 (84 built) | - |
| t2m splice, set a (24 held-out sentences) | 0.473 | 0.291 | same 24 real clips 0.123 / 0.014 |

Notes
- Word spans: A9 video CTC word peaks cut at midpoints, bounded by the lip-activity span (D2 audio timings are on TTS).
- Patient likeness passes: spliced clips keep semg3's real aperture range, speed and rate (they are real frames).
- GPU: Huge 0.08 h + v1.8 0.05 h. CPU build on cpu_short (cs nodes; the cs queue estimate was Nov 29).
- Files: t2m/{a,b}/, t2m/gate_g3.{md,json}, t2m/judge_*.jsonl, t2m/v18_scores.json, t2m/heldout.txt.
