# Text-to-mouth step 1b: splice with s3ov_train added (README A12), 2026-11-09

Inventory: 216 s3_train + 236 s3ov_train clips (26 held out, heldout_s3ov.txt) = 452 clips, 584 words (step 1: 50),
746 diphone types (255). G3 unchanged (A11). v1.8 trained on s3_train and s3ov_train (incl. the held-out clips): its
numbers are optimistic.

| set | n | in-vocab | valid | Huge (<=0.372) | sharp | likeness | v1.8 pooled / capped | step 1 Huge | G3 |
|---|---|---|---|---|---|---|---|---|---|
| a: 24 s3_train held-out | 24 | 1.00 | 1.00 | 0.455 | 0.90 | ok | 20.0% / 0.223 | 0.473 | FAIL |
| b: 100 D2 sentences | 100 | 0.60 | 0.96 | 0.868 | 0.91 | out | 94.9% / 0.833 | 0.909 | FAIL |
| c: 26 s3ov_train held-out | 26 | 0.76 | 1.00 | 0.870 | 0.93 | out | 80.1% / 0.722 | - | FAIL |
| real clips of a | 24 | - | 1.00 | 0.123 | 0.98 | ok | 1.5% / 0.014 | | |
| real clips of c | 26 | - | 1.00 | 0.271 | 1.11 | out (speed 0.80 < 0.81) | 10.3% / 0.094 | | |

A12 stop rule (b or c > 0.6 on Huge): FIRES. Recommendation as pre-registered: close the synthetic-video track.
- More vocabulary (in-vocab 27% -> 60% on b) moved readability only 0.909 -> 0.868; on c the spliced clips read 0.870
  vs 0.271 for the same sentences' real clips.
- b and c fall below the real s3_train likeness band (smaller aperture range, slower). The real s3ov clips are also
  slightly outside it on speed, so the s3_train band is tight for open-vocab speech.
- GPU: prep 0.23 h + Huge 0.13 h + v1.8 0.06 h = 0.42 h.
