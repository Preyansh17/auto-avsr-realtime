# OOV generalization probe: LP_low5_s1

**OOV PROBE INVALID: n=2/2 new sentences, seed 1 | ramble FT 0/2 vs zero-shot 0/2 (ok, limit +4%) | short+silent FT 0/2 (ok, limit 4%) | PER FT 0.187 vs zero-shot 0.921, paired delta n/a [n/a, n/a] (n/a, limit +0.15)**
**INVALID: 2/2 sentences are patient/ASR sentences (e.g. 'how do you feel'); this is not an out-of-set probe**

Sentences: 2 from `smoke2_sentences.json`; 2 of them equal a patient or ASR sentence (checked against 348 known patient sentences). PER mode: computed. Mean fraction of tokens unseen in the 73-word training vocabulary: 0.12.

## Definitions

- Expected duration = 1.82 + 0.526 x words (OLS on 283 real tts_train clips; residual sd 1.07 s; real sec/word ratio-of-sums 0.85).
- RAMBLE: duration > 2 x expected. SHORT: < 0.5 x expected. SILENT: rms < 0.005. `ramble (chars)` is the same rule with expected duration fit on characters (sensitivity to longer words).
- PER: PathBench PEREvaluator against the clip's OWN target text (there is no ground truth for new sentences).
- Verdict limits: ramble <= zero-shot + 4%; short+silent <= 4%; mean paired PER(FT) - PER(zero-shot) <= +0.15.

## Arms (same text, same reference, 1 seed)

| metric | LP_low5_s1 [ft] | R1b_stitch10_s1 [zs] |
|---|---:|---:|
| clips | 2 | 2 |
| ramble (>2x expected) | 0 (0%; 95% CI 0%-66%) | 0 (0%; 95% CI 0%-66%) |
| ramble (chars) | 0 | 0 |
| short (<0.5x) | 0 | 0 |
| silent | 0 | 0 |
| within +-20% of expected | 50% | 0% |
| duration / expected: median [p10, p90] | 0.94 [0.79, 1.09] | 1.08 [0.63, 1.52] |
| sec per word: mean (median) [p10, p90] | 0.84 (0.84) [0.76, 0.91] | 0.93 (0.93) [0.59, 1.27] |
| longest clip (s) | 5.6 | 8.1 |
| PER mean (median, sd) | 0.187 (0.187, 0.11) n=2 | 0.921 (0.921, 0.11) n=2 |

Paired PER delta LP_low5_s1 - R1b_stitch10_s1: n/a (bootstrap 95% CI [n/a, n/a], 2 sentences).

## By word count

| group | n | LP_low5_s1: ramble / PER | R1b_stitch10_s1: ramble / PER |
|---|---:|---:|---:|
| 4-5 words | 1 | 0/1 / 0.11 | 0/1 / 1.00 |
| 6-8 words | 1 | 0/1 / 0.26 | 0/1 / 0.84 |
| 9-12 words | 0 | 0/0 / n/a | 0/0 / n/a |

## By share of unseen words (median split)

| group | n | LP_low5_s1: ramble / PER | R1b_stitch10_s1: ramble / PER |
|---|---:|---:|---:|
| lower-OOV half | 1 | 0/1 / 0.26 | 0/1 / 0.84 |
| higher-OOV half | 1 | 0/1 / 0.11 | 0/1 / 1.00 |

## Caveats

- One seed, 2 sentences: one clip is 50 points of ramble rate and the PER delta CI is wide. This is a screening probe for memorisation/collapse, not a ranking; the headline comparison is the 3-seed tts_test evaluation.
- PER here is an ASR-phoneme mismatch against the target text, so it also rises with harder (rarer, longer) words; read it as FT relative to zero-shot on identical text, not against the patient's real PER (0.665 on in-domain text).
- Ramble is duration-only. A fluent but wrong utterance (a memorised patient sentence said instead of the target) shows up as high PER, not as ramble: inspect the highest-PER FT clips by ear.
- Per-clip table: `score_smoke2/oov_clips.csv`; PathBench items (for pb_score_items.py cross-check): `score_smoke2/oov_pb_items.csv`.
