# Gate G3, text-to-mouth step 1 (README A11)

Real s3_train per-clip p10..p90: aperture range 0.175..0.283, speed 0.81..1.43, active sec/word 0.303..0.505

| set | n | in-vocab words | validity (>=0.98) | Huge readability (<=0.372) | Huge WER-0 | sharpness (>=0.7) | range | speed | sec/word | likeness | v1.8 pooled / capped | G3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a | 24 | 1.00 | 1.00 | 0.473 | 0.12 | 0.88 | 0.197 | 1.11 | 0.341 | ok | 27.7 / 0.291 | FAIL |
| b | 100 | 0.27 | 0.82 | 0.909 | 0.01 | 0.89 | 0.198 | 1.09 | 0.338 | ok | 116.0 / 0.893 | FAIL |
| a_real | 24 | - | 1.00 | 0.123 | 0.67 | 0.98 | 0.209 | 1.09 | 0.407 | ok | 1.5 / 0.014 | PASS |

G3 (set b): FAIL. Stop rule (set a readability > 0.6): does not fire.
D2 G-LSft on the same 100 sentences: Huge 0.839, v1.8 93.59% / 0.863.
