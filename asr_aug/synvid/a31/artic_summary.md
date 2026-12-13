# 7.31.2 articulation: real vs synthetic, B70 paired by sentence

real clips 70; first-frame leakage problems: 0 same-clip, 0 template unknown

| contrast | metric | n sent | real mean | synth mean | ratio | mean diff [95% CI] | verdict |
|---|---|---|---|---|---|---|---|
| v7 - real | open_p95 | 69 | 0.422 | 0.569 | 1.35 | +0.147 [+0.129, +0.165] | larger |
| v7 - real | open_rng | 69 | 0.394 | 0.493 | 1.25 | +0.099 [+0.079, +0.119] | larger |
| v7 - real | open_act | 69 | 0.248 | 0.337 | 1.36 | +0.089 [+0.079, +0.098] | larger |
| v7 - real | speed_act | 69 | 2.556 | 2.497 | 0.98 | -0.058 [-0.187, +0.072] | matches |
| v7 - real | spw | 69 | 0.387 | 0.613 | 1.58 | +0.226 [+0.210, +0.242] | larger |
| v7 - real | J | 69 | 0.076 | 0.165 | 2.16 | +0.089 [+0.052, +0.127] | larger |
| v7 - real | stock | 69 | 0.189 | 0.212 | 1.12 | +0.023 [-0.031, +0.076] | unresolved |
| c4 - real | open_p95 | 69 | 0.422 | 0.423 | 1.00 | +0.001 [-0.018, +0.019] | matches |
| c4 - real | open_rng | 69 | 0.394 | 0.379 | 0.96 | -0.015 [-0.034, +0.004] | matches |
| c4 - real | open_act | 69 | 0.248 | 0.252 | 1.02 | +0.004 [-0.006, +0.014] | matches |
| c4 - real | speed_act | 69 | 2.556 | 1.992 | 0.78 | -0.563 [-0.696, -0.432] | smaller |
| c4 - real | spw | 69 | 0.387 | 0.542 | 1.40 | +0.156 [+0.132, +0.179] | larger |
| c4 - real | J | 69 | 0.076 | 0.207 | 2.71 | +0.131 [+0.090, +0.174] | larger |
| c4 - real | stock | 69 | 0.189 | 0.216 | 1.14 | +0.027 [-0.025, +0.075] | unresolved |
| v7 - c4 | open_p95 | 69 | 0.423 | 0.569 | 1.35 | +0.146 [+0.134, +0.158] | larger |
| v7 - c4 | open_rng | 69 | 0.379 | 0.493 | 1.30 | +0.114 [+0.100, +0.129] | larger |
| v7 - c4 | open_act | 69 | 0.252 | 0.337 | 1.34 | +0.085 [+0.078, +0.092] | larger |
| v7 - c4 | speed_act | 69 | 1.992 | 2.497 | 1.25 | +0.505 [+0.437, +0.575] | larger |
| v7 - c4 | spw | 69 | 0.542 | 0.613 | 1.13 | +0.070 [+0.052, +0.090] | larger |
| v7 - c4 | J | 69 | 0.207 | 0.165 | 0.80 | -0.042 [-0.076, -0.006] | smaller |
| v7 - c4 | stock | 69 | 0.216 | 0.212 | 0.98 | -0.004 [-0.047, +0.040] | matches |

Artificially easier (V7 J below real AND V7 opening larger): **False**
