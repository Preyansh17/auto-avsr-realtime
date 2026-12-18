# OOV generalization probe: FT_A_r16_epoch_08_ft_stitch5_oov_sentences_s1

**MISSING clips: FT_A_r16_epoch_08_ft_stitch5_oov_sentences_s1: 50; FT_zs_ft_stitch5_oov_sentences_s1: 50**

Sentences: 50 from `oov_sentences.json`; 0 of them equal a patient or ASR sentence (checked against 348 known patient sentences). PER mode: off. Mean fraction of tokens unseen in the 73-word training vocabulary: 0.79.

## Definitions

- Expected duration = 1.82 + 0.526 x words (OLS on 283 real tts_train clips; residual sd 1.07 s; real sec/word ratio-of-sums 0.85).
- RAMBLE: duration > 2 x expected. SHORT: < 0.5 x expected. SILENT: rms < 0.005. `ramble (chars)` is the same rule with expected duration fit on characters (sensitivity to longer words).
- PER: PathBench PEREvaluator against the clip's OWN target text (there is no ground truth for new sentences).
- Verdict limits: ramble <= zero-shot + 4%; short+silent <= 4%; mean paired PER(FT) - PER(zero-shot) <= +0.15.

## Arms (same text, same reference, 1 seed)

| metric |  |
|---|
| clips |  |
| ramble (>2x expected) |  |
| ramble (chars) |  |
| short (<0.5x) |  |
| silent |  |
| within +-20% of expected |  |
| duration / expected: median [p10, p90] |  |
| sec per word: mean (median) [p10, p90] |  |
| longest clip (s) |  |
| PER mean (median, sd) |  |

## By word count

| group | n |  |
|---|---:|
| 4-5 words | 0 |  |
| 6-8 words | 0 |  |
| 9-12 words | 0 |  |

## By share of unseen words (median split)

| group | n |  |
|---|---:|
| lower-OOV half | 0 |  |
| higher-OOV half | 0 |  |

## Caveats

- One seed, 50 sentences: one clip is 2 points of ramble rate and the PER delta CI is wide. This is a screening probe for memorisation/collapse, not a ranking; the headline comparison is the 3-seed tts_test evaluation.
- PER here is an ASR-phoneme mismatch against the target text, so it also rises with harder (rarer, longer) words; read it as FT relative to zero-shot on identical text, not against the patient's real PER (0.665 on in-domain text).
- Ramble is duration-only. A fluent but wrong utterance (a memorised patient sentence said instead of the target) shows up as high PER, not as ramble: inspect the highest-PER FT clips by ear.
- Per-clip table: `score_plan_dry2/oov_clips.csv`; PathBench items (for pb_score_items.py cross-check): `score_plan_dry2/oov_pb_items.csv`.
