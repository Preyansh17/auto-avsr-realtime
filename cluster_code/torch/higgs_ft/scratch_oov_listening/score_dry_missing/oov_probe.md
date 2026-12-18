# OOV generalization probe: LP_low5_s1

**OOV PROBE INVALID: n=40/41 new sentences, seed 1 | ramble FT 1/40 vs zero-shot 4/40 (ok, limit +4%) | short+silent FT 0/40 (ok, limit 4%) | PER FT n/a vs zero-shot n/a, paired delta n/a [n/a, n/a] (n/a, limit +0.15)**
**INVALID: 40/41 sentences are patient/ASR sentences (e.g. 'do you know what they will do'); this is not an out-of-set probe**
**MISSING clips: LP_low5_s1: 1; R1b_stitch10_s1: 1**

Sentences: 41 from `standin_missing.json`; 40 of them equal a patient or ASR sentence (checked against 348 known patient sentences). PER mode: off. Mean fraction of tokens unseen in the 73-word training vocabulary: 0.04.

## Definitions

- Expected duration = 1.82 + 0.526 x words (OLS on 283 real tts_train clips; residual sd 1.07 s; real sec/word ratio-of-sums 0.85).
- RAMBLE: duration > 2 x expected. SHORT: < 0.5 x expected. SILENT: rms < 0.005. `ramble (chars)` is the same rule with expected duration fit on characters (sensitivity to longer words).
- PER: PathBench PEREvaluator against the clip's OWN target text (there is no ground truth for new sentences).
- Verdict limits: ramble <= zero-shot + 4%; short+silent <= 4%; mean paired PER(FT) - PER(zero-shot) <= +0.15.

## Arms (same text, same reference, 1 seed)

| metric | LP_low5_s1 [ft] | R1b_stitch10_s1 [zs] |
|---|---:|---:|
| clips | 40 | 40 |
| ramble (>2x expected) | 1 (2%; 95% CI 0%-13%) | 4 (10%; 95% CI 4%-23%) |
| ramble (chars) | 3 | 3 |
| short (<0.5x) | 0 | 0 |
| silent | 0 | 0 |
| within +-20% of expected | 50% | 35% |
| duration / expected: median [p10, p90] | 0.99 [0.67, 1.77] | 1.19 [0.75, 1.92] |
| sec per word: mean (median) [p10, p90] | 0.97 (0.88) [0.61, 1.44] | 1.18 (1.06) [0.63, 1.79] |
| longest clip (s) | 12.4 | 26.7 |
| PER mean (median, sd) | n/a (n/a, n/a) n=0 | n/a (n/a, n/a) n=0 |

Paired PER delta LP_low5_s1 - R1b_stitch10_s1: n/a (bootstrap 95% CI [n/a, n/a], 0 sentences).

## By word count

| group | n | LP_low5_s1: ramble / PER | R1b_stitch10_s1: ramble / PER |
|---|---:|---:|---:|
| 4-5 words | 16 | 0/16 / n/a | 0/16 / n/a |
| 6-8 words | 21 | 1/21 / n/a | 2/21 / n/a |
| 9-12 words | 3 | 0/3 / n/a | 2/3 / n/a |

## By share of unseen words (median split)

| group | n | LP_low5_s1: ramble / PER | R1b_stitch10_s1: ramble / PER |
|---|---:|---:|---:|
| lower-OOV half | 20 | 1/20 / n/a | 3/20 / n/a |
| higher-OOV half | 20 | 0/20 / n/a | 1/20 / n/a |

## Caveats

- One seed, 41 sentences: one clip is 2 points of ramble rate and the PER delta CI is wide. This is a screening probe for memorisation/collapse, not a ranking; the headline comparison is the 3-seed tts_test evaluation.
- PER here is an ASR-phoneme mismatch against the target text, so it also rises with harder (rarer, longer) words; read it as FT relative to zero-shot on identical text, not against the patient's real PER (0.665 on in-domain text).
- Ramble is duration-only. A fluent but wrong utterance (a memorised patient sentence said instead of the target) shows up as high PER, not as ramble: inspect the highest-PER FT clips by ear.
- Per-clip table: `score_dry_missing/oov_clips.csv`; PathBench items (for pb_score_items.py cross-check): `score_dry_missing/oov_pb_items.csv`.
