# nemotron: synthetic augmentation results

Test = split_v1 merged (40 clips): known-word 36, unseen-word 4 (contain ['bad', 'hello', 'music', 'tired']). WER in %, mean +- sd over seeds; delta = paired bootstrap vs R over sentences (seed-averaged), 95% interval. The unseen subset has 4 sentences: indicative only.

| arm | seeds | val | test all | delta all | known | delta known | unseen | delta unseen | unseen-word hit | S/D/I (all, mean) |
|---|---|---|---|---|---|---|---|---|---|---|
| R | 3 | - | 10.61 +- 0.68 | ref | 9.55 +- 1.01 | ref | 23.53 +- 5.88 | ref | 12/12 | 16.3/6.3/1.0 |
| S | 3 | - | 15.70 +- 0.45 | +5.08 [-3.12, +14.14] | 16.99 +- 0.49 | +7.44 [-1.15, +16.75] | 0.00 +- 0.00 | -23.53 [-51.28, -6.06] | 12/12 | 14.0/18.0/3.0 |
| M0.5 | 3 | - | 8.67 +- 0.52 | -1.94 [-4.76, +0.61] | 7.61 +- 0.56 | -1.94 [-5.06, +0.79] | 21.57 +- 6.79 | -1.96 [-6.25, +0.00] | 12/12 | 13.0/5.0/1.3 |

## Two-level bootstrap vs R (seeds all; 10000 draws; Holm over 2 arms)

| arm | seeds | ref seeds | delta all (pp) | 95% interval | p (two-sided) | Holm threshold | helps? |
|---|---|---|---|---|---|---|---|
| M0.5 | 3 | 3 | -1.94 | [-6.29, +1.55] (at Holm level) | 0.2326 | 0.0250 | no detectable effect |
| S | 3 | 3 | +5.08 | [-3.37, +14.47] (at Holm level) | 0.2678 | 0.0500 | no detectable effect |
