# Gate G3, text-to-mouth step 1 (README A11)

Real s3_train per-clip p10..p90: aperture range 0.175..0.283, speed 0.81..1.43, active sec/word 0.303..0.505

| set | n | in-vocab words | validity (>=0.98) | Huge readability (<=0.372) | Huge WER-0 | sharpness (>=0.7) | range | speed | sec/word | likeness | v1.8 pooled / capped | G3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a | 24 | 1.00 | 1.00 | 0.455 | 0.17 | 0.90 | 0.218 | 1.05 | 0.390 | ok | 20.0 / 0.223 | FAIL |
| b | 100 | 0.60 | 0.96 | 0.868 | 0.01 | 0.91 | 0.165 | 0.90 | 0.300 | out | 94.9 / 0.833 | FAIL |
| c | 26 | 0.76 | 1.00 | 0.870 | 0.04 | 0.93 | 0.160 | 0.87 | 0.264 | out | 80.1 / 0.722 | FAIL |
| a_real | 24 | - | 1.00 | 0.123 | 0.67 | 0.98 | 0.209 | 1.09 | 0.407 | ok | 1.5 / 0.014 | PASS |
| c_real | 26 | - | 1.00 | 0.271 | 0.46 | 1.11 | 0.188 | 0.80 | 0.363 | out | 10.3 / 0.094 | FAIL |

G3 (set b): FAIL. Stop rule (set a readability > 0.6): does not fire. A12 stop rule (set b or c > 0.6): fires.
D2 G-LSft on the same 100 sentences: Huge 0.839, v1.8 93.59% / 0.863.
