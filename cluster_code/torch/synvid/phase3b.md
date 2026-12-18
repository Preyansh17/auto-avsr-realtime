# Phase 3b results (plan section 11, README A10), 2026-11-08

G-LSft checkpoint-3000 on the D2 pilot templates. Frozen gate table (zero-shot USR 2.0 Huge judge) plus the v1.8 lip model as a descriptive second judge (phone front end, beam 10, ctc 0.1, no LM). No val/test/oov/s3ov_test/rainbow clips. D2 decision unchanged.

| arm | n | crop | readability (Huge, <=0.372) | leak (<=0.05) | rate ratio (0.85-1.15) | sharpness (>=0.7) | Huge WER-0 | v1.8 pooled WER | v1.8 capped mean | v1.8 leak |
|---|---|---|---|---|---|---|---|---|---|---|
| D2 G-LSft (stretched 1.47x) | 100 | 1.00 | 0.839 | 0.110 | 0.97 | 0.64 | 0.01 | 93.59% | 0.863 | 0.16 |
| 3b.1a rate_a (normal rate) | 100 | 1.00 | 0.883 | 0.110 | 0.79 | 0.64 | 0.01 | 92.57% | 0.875 | 0.12 |
| 3b.1b rate_b (normal rate + inserted silence) | 100 | 1.00 | 0.925 | 0.160 | 1.00 | 0.64 | 0.00 | 105.66% | 0.920 | 0.22 |
| 3b.2 own (template's own sentence, retimed) | 90 | 1.00 | 0.433 | n/a | 0.80 | 0.65 | 0.26 | 23.16% | 0.243 | n/a |
| real templates of the 90 own clips (Huge) | 90 | - | 0.068 | - | 1.00 | 1.00 | 0.74 | - | - | - |

Notes
- Audio rate does not explain the D2 failure: normal-rate audio (0.883) and normal-rate words with inserted silence (0.925) are no better than stretched audio (0.839).
- Own sentence reads much better (0.433 Huge, 0.243 v1.8), but these 90 pairs are G-LSft training pairs, and even so readability drops from 0.068 on the same real clips to 0.433 after regeneration. Sharpness stays at 0.65 of real in every arm.
- The 3b.2 leak column is undefined (template sentence = target).
- 10 of 100 templates had no retimed own-sentence TTS from the A9 prep and are left out of 3b.2.
- First run lost 15/1/4 clips (rate_a/rate_b/own) to a shared LatentSync temp directory (three jobs in one checkout); missing clips regenerated sequentially, same seed and settings.
- GPU: arms 1.73 h + reruns 0.27 h + v1.8 0.13 h = about 2.1 GPU-h (cap 3).
- Files: phase3b/{rate_a,rate_b,own}/, results/synvid_gate/phase3b_gate.{md,json}, phase3b/v18/run/.
