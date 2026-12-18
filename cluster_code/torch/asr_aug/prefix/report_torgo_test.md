# Whisper prefix re-decode, torgo test, best/ (seeds [1, 2, 3, 4, 5, 6, 7])

| arm | runs | published WER | trained-prompt WER | change mean (min, max) | styled hyps pub -> sotsot |
|---|---|---|---|---|---|
| R | 7 | 33.47 +- 2.63 | 37.97 +- 3.34 | +4.50 (-0.47, +14.36) | 0.47 -> 0.00 |
| M0.5 | 7 | 33.09 +- 1.62 | 35.76 +- 1.39 | +2.67 (+0.67, +4.36) | 0.33 -> 0.00 |
| M0.5sc | 7 | 32.10 +- 1.11 | 33.61 +- 1.40 | +1.51 (+0.40, +2.75) | 0.23 -> 0.00 |

Deltas vs R:

| arm | prompt | delta | Welch p | sentence bootstrap 95% |
|---|---|---|---|---|
| M0.5 | published | -0.38 | 0.7494 | [-1.48, +0.73] |
| M0.5 | sotsot | -2.21 | 0.1450 | [-5.13, +0.02] |
| M0.5sc | published | -1.37 | 0.2395 | [-2.35, -0.39] |
| M0.5sc | sotsot | -4.35 | 0.0129 | [-7.21, -2.31] |
