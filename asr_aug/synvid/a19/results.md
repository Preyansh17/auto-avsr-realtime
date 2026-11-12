# A19 result: A18 arms on the offline sets (scored 2026-11-11)

Pre-registration: `../README.md` A19. Scorer `a19_score.py`, output `/scratch/pa2753/synvid/a19/score.json`. Counts only.
Arms A0 (no support video), A1 (real support video), A3x1 / A3x5 (generated support video, 1x / 5x), seeds 4-6, model alone.
All 12 run jobs COMPLETED (sacct). Reproduction check on v0_T W errors: A0 23, A1 18, A3x1 19, A3x5 19 (A18: 23 / 18 / 18 / 18): ok.

WiSE 0.75 (primary), errors summed over 3 seeds:

| set (clips) | A0 | A1 | A3x1 | A3x5 | A3x1 - A0 | A3x5 - A0 | A1 - A0 |
|---|---|---|---|---|---|---|---|
| OOV50 (50) | 23 | 23 | 30 | 28 | +7 [0, 16] | +5 [-4, 17] | 0 [-9, 9] |
| s3ov_test (53) | 75 | 68 | 76 | 80 | +1 [-12, 16] | +5 [-8, 21] | -7 [-21, 6] |
| s3_test (30) | 3 | 3 | 3 | 4 | 0 [0, 0] | +1 [0, 3] | 0 [0, 0] |

Descriptive a1.0: OOV50 15 / 20 / 20 / 23; s3ov_test 77 / 62 / 86 / 80 (A1 - A0 -15 [-38, 2]); s3_test 3 / 3 / 3 / 4.

Reading (no gate): no detectable change on any set. Generated clips are never below A0; real support video is below A0 only on
s3ov_test and not significantly. Not comparable with 4.24 / 6.65 / 0.59 (pool-only arms, raw-video crops).
