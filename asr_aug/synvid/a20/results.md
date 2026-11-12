# A20 result: generic-text generated video on the in-home clips (scored 2026-11-11)

Pre-registration: `../README.md` A20. Scorer `a20_score.py`, output `/scratch/pa2753/synvid/a20/score.json`. Counts only.
R = 570 unique real pool clips (888 rows with real x4); RS = R + 285 generated clips (A16 generator) of random leak-checked
DailyDialog sentences. Seeds 1-5, single models, model alone (WiSE 0.75, beam 10, CTC 0.1). All 11 jobs COMPLETED (sacct).

Reproduction check: R mean in-home errors 121.0 vs F1 plain 112 (within 15): ok.

| set (clips / words) | R errors (5 seeds) | RS errors | RS - R [95% CI] | reading |
|---|---|---|---|---|
| **in-home (193 / 1116), primary** | 605 (121.0 per model) | 634 (126.8) | **+29 [-16, 74]** | no detectable change |
| OOV50 (50 / 228) | 40 | 44 | +4 [-6, 17] | no detectable change |
| s3ov_test (53 / 346) | 128 | 133 | +5 [-8, 17] | no detectable change |
| s3_test (30 / 169) | 5 | 7 | +2 [0, 5] | no detectable change |

In-home per seed, R: 128 / 126 / 125 / 119 / 107; RS: 118 / 136 / 123 / 131 / 126.
Descriptive a1.0: in-home 628 vs 647, +19 [-29, 69]; OOV50 +13 [-5, 38]; s3ov_test -23 [-58, 5]; s3_test +1 [0, 3].

Reading: adding generated video of generic sentences does not lower in-home errors; every WiSE 0.75 point estimate is on the
harm side. Chain decode not built (runs only on "gain"). Track stays closed; the LTX-2.3 gate and G4b in PLAN.md 5.5 are not run.
