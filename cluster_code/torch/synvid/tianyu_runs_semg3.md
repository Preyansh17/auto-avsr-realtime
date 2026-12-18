# Tianyu semg3 runs — read-only survey (2026-11-09, pa2753)

Read-only over ssh torch. Nothing written under /scratch/th3482, no jobs, no copies of data off torch.
All "self-computed" numbers come from read-only python on the login node over Tianyu's predictions.json /
summary.json files. Paired bootstrap = 5000 resamples over clips, 95% interval (mine) unless marked as
Tianyu's own (his scripts: 10000 resamples, seed 0).

## e) Access

| folder (runs/) | access |
|---|---|
| s3v34 | **readable** (ACL `A:fd:pa2753:rxtncy`, 264 GB) |
| s3deliver, semg_pat_scale1, semg_pat_scale1_bp, semg_oct1_scale1, semg_oct1_scale2 | **denied** (no pa2753 ACE) |
| all other semg2_*, semg_oct1_* (~135), semg_pat_* (~80 incl. s3a/b/c/d, s3ov_*, s3stream_*, s3twopass_lat, usr2*, stream2c*) | **denied** |
| streaming_* (17 dirs, Jul 21-23) | readable, but July Nemotron audio ASR, not semg3 lip-reading; not surveyed |
| data/patients/splits/semg3_opt_20261108_v1, semg3_rcv_20261109_v1, s3deliver_v1..v8b | readable |
| /scratch/th3482/projects/auto-avsr/worktree_* (needed by his cmp scripts) | denied |

Runs using the two splits (grep of configs/scripts in s3v34): semg3_opt_20261108_v1 → home_eval.sbatch,
bp/submit_hw1.sh (HW1), s3v34_soupev_bp.sbatch default; semg3_rcv_20261109_v1 → bp/submit_hw2.sh (HW2),
resub_hw2.sh, submit_tw1.sh + tw_ft.sbatch (TW1), chain/chainv/chainav/decgrid/pvocab/plm/homelm sbatch,
home_lm.sbatch. HW3/HW4 use semg3_rcvav_20261109_v1 (AV twin: old-session audio stripped). D0-D4 use
s3deliver_v8 / v8b.

So everything below is from **runs/s3v34 only**. No streaming result exists in it: every summary.json has
stream_chunk=0 → all numbers are **offline**.

## Test sets (role → clips / words)
test53 = dc_s3ov_test 53/346 · OOV50 = dc_s3_oov 50/228 · s3_test = dc_s3_test 30/169 · rainbow 6/98 ·
v3.4 test57 = dc_v34_test 57/363 (pk_v34_test = Pocket view of same 57) · in-home fixed test48 = dc_home_test
48/301 (dates 11-02..11-04) · in-home dev145 = dc_home_dev 145/815 (10-28..10-31) · home random CV =
rcv{0-4}_home_val, 193/1116 (0 val sentences repeated in the fold's home train) · real117 CV =
dc_real_f{0,1,2}, 117/685.

Training roles: w50 = dc_s3_train 240 · open-vocab = dc_s3ov_train 262 · real/conversation = dc_real_all 117
(×4 weight; 113-117 after guards) · v3.4 = dc_v34_train 298 (phone view; pk_ = Pocket view, same 298) ·
in-home = homefit_home_train 107 (date split) / rcv{k}_home_train 153-155 (random CV), ×4.
Recipe everywhere ("F1"/v1.8): USR2 Huge init, 1000 upd, accum 4, lr 2e-5, warmup 100, all video augs, ckpt
on dc_val108; decode beam 10, CTC 0.1. "soup" = uniform soup of seeds 1,3,42,7 + WiSE α=0.75.
Chain = in-beam Qwen2.5-0.5B word fusion 0.1 (+ int8/fp16 sim) + Qwen N-best rerank (λ 0.5).

## a) Results table (offline, lip-only V unless noted)

| run | training data | test | LM | WER (err/words) | seeds/soup | source |
|---|---|---|---|---|---|---|
| D0 F1 (delivered v1.8) | w50+ov262+real117×4 | test53 | no | 6.65 (23/346) | delivered soup | runs/d0/deliv_v/summary.json |
| D0 F1 | same | OOV50 / s3_test | no | 3.51 (8/228) / 0.59 (1/169) | delivered | same |
| D0 F1 | same | test57 / pk test57 | no | 7.44 (27/363) / 6.89 (25/363) | delivered | same |
| D1 F1 chain (deployed setting) | same | test53 / test57 | wfus+Qwen0.5B c0 λ.5 | 6.07 / 4.96 (pooled 5.50) | delivered | runs/d1/sel_v1.txt |
| D1 best val-tuned rerank | same | test53 / test57 | wfus+Qwen2.5-3B ctx "both" d4 λ.5 | 4.34 / 4.13 (pooled 4.23; dWER −1.27 [−2.87,+0.14]) | delivered | runs/d1/sel_v1.txt |
| D2 ctrl (torch) | = F1 data | test53 / test57 / OOV50 | no | 7.44 / 6.61 / 3.40 (103/1384, 96/1452, 31/912) | 4 seeds pooled, α.75 | runs/d2/ctrl/seed*/a0.75 |
| D2 ctrl soup | = F1 data | test53 / test57 / OOV50 | no | 6.65 (23) / 7.16 (26) / 3.95 (9) | soup | runs/d2/ctrl/soup4_a0.75/plain |
| D2 v34 | +v3.4 298 | test53 / test57 / OOV50 | no | 6.36 / 5.37 / 3.29 (88/1384, 78/1452, 30/912) | 4 seeds pooled, α.75 | runs/d2/v34/seed*/a0.75 |
| D2 v34 soup | +v3.4 298 | test53 / test57 / OOV50 / pk57 | no | 6.65 (23) / 4.96 (18) / 3.07 (7) / 5.79 (21) | soup | runs/d2/v34/soup4_a0.75/plain |
| D4 v34 / v34pk / v34x2 (BP L40S) | +v3.4 / +v3.4+pocket298 / v3.4×2 | test57 | no | 6.06 / 5.10 / 5.92 (88, 74, 86 /1452) | 4 seeds, α1.0 | runs/d4/*/seed*/a1.0 |
| D4 same | same | test53 | no | 6.58 / 6.86 / 7.15 (91, 95, 99 /1384) | 4 seeds, α1.0 | same |
| D3 AV avphone_rms | +v3.4, AV w/ phone audio | test57 | no | 4.32 (47/1089) — **uses audio** | 3 seeds | runs/d3_from_bp/avphone_rms |
| D3 V-only twin | +v3.4 | test57 | no | 6.15 (67/1089) | 3 seeds α.75 | runs/d3_from_bp/v |
| D2cv ctrl | w50+ov+real_trf×4 | real117 CV | no | 6.57 (45/685) | soup per fold | runs/d2cv/sum/cmp_soup_v1.json |
| D2cv v34 | +v3.4 | real117 CV | no | 6.42 (44/685); dWER −0.15 [−1.62,+1.25] (Tianyu) | soup | same |
| D2cv ctrl / v34 chain | as above | real117 CV | wfus+Qwen0.5B λ.5 | 5.84 / 5.84 (40/685 each) | soup | runs/d2cv/sum/cmp_chain_v1.json |
| F1 plain | F1 data, no home | home193 (all) | no | 10.04 (112/1116) | delivered | home_eval_v1/bp/decgrid/F1/c0.1_b10 (self-scored) |
| F1 plain | | test48 / dev145 | no | 5.65 (17/301) / 11.66 (95/815) | delivered | same; home_eval_v1/dec/F1 |
| F1 chain q8 | | home193 | fusion only | 10.30 (115/1116) | delivered | home_eval_v1/tune/chainq8_Qwen2.5-0.5B.json |
| F1 chain q8 + rerank | | home193 | Qwen0.5B app45 ctx λ.5 fixed | **7.26 (81/1116)**; vs noLM −29 [−47,−13] (Tianyu) | delivered | same |
| App on phone (actual outputs) | | home193 | deployed chain | 7.53 (84/1116), exact 147/193 | delivered | tune/*.json "ref" (app_top1.json) |
| HW1 hm0 | F1 data + v3.4 | test48 / dev145 | no | 5.65 (17/301) / 11.66 (95/815) | soup 1,7,42,3 | bp/hw1/hm0/main/soup71423_a0.75 |
| HW1 hm4 | + homefit_home_train 107×4 | test48 | no | 5.98 (18/301) | soup | bp/hw1/hm4/main/… |
| HW1 hm4c3 | hm4, train CTC 0.3 | test48 | no | **4.98 (15/301)** | soup | bp/hw1/hm4c3/main/… |
| HW1 hm4 date-CV | homecv{0-3} | dev145 | no | 11.78 (96/815) α.75 both seeds; 12.76/14.11 α1.0 | seeds 1,7 | bp/hw1cv |
| HW2 rc0 | F1 data + v3.4, no home | home193 rand CV | no | 10.95 (195/1781 summary-pooled) | 2 seeds, α1.0 | bp/hw2/rc0 |
| HW2 rh4 | + rcv home_train×4 | home193 rand CV | no | 10.41 (208/1999) | 2 seeds | bp/hw2/rh4 |
| HW2 rh4sp | + home×4, spoken targets | home193 rand CV | no | **8.55 (171/1999)**; s1 7.71 (86/1116), s7 9.59 (107/1116) | 2 seeds | bp/hw2/rh4sp |
| TW1 rh4sp / rh4spc3 (torch) | as rh4sp / + CTC 0.3 | home193 rand CV | no | 9.01 (201/2232) / 9.14 (204/2232) | 2 seeds | runs/tw1 |
| chainv rh4sp | rh4sp | home193 rand CV | fusion only (q8 sim) | s1 7.08 (79/1116), s7 9.41 (105/1116) | per seed | bp/chainv/rh4sp_a1 (self-scored) |
| HW3 avh4 AV | rh4 data, AV with home audio | home193 rand CV | no / fusion | s1 11.74 / 11.56; s7 11.20 / 10.75 | per seed | bp/chainav/hw3 (self-scored) |
| HW3 avh4, V decode | same weights | home193 | fusion | s1 10.04, s7 10.66 | per seed | same |
| pvocab bias on F1 | F1 | home193 rand CV | in-beam rare-word bonus β1 | 9.50 (106/1116) vs β0 10.04 | F1 | bp/pvocab_rcv/F1/b* |

pvocab: β0 = 112/1116 (10.04), β1 = 106 (9.50), β2 = 107 (9.59), β3 = 845 (75.7, broken).

## b) Data scaling

**+v3.4 (298 phone-view clips), D2 torch, 4 seeds, α 0.75, seed-pooled errors (ctrl → v34):**
test57 96 → 78 /1452 (6.61 → 5.37); soup 26 → 18 /363 (7.16 → 4.96).
test53 103 → 88 /1384 (7.44 → 6.36); soup 23 → 23 (no change).
OOV50 31 → 30 /912; s3_test 4 → 4. pk test57 97 → 96.
real117 CV: soup 45 → 44 /685, dWER −0.15 [−1.62,+1.25]; chain 40 → 40, 0.00 [−1.09,+1.08] (Tianyu's bootstrap).
in-home dev145 (no home training): ctrl soup 97 → v34 soup 105 /815 (single seeds ctrl 91-107, v34 105-115) —
v3.4 did **not** help in-home, slightly worse.
**+Pocket view (D4, α1.0):** test57 88 → 74 /1452 vs v34; v34x2 control 86 → the gain is the 2nd view, not the
doubled weight. test53 91 → 95 (no gain). real117 CV f1+f2 only: 98 → 89 (α1.0) / 98 → 100 (α.75).
**+in-home data:**
- Date split (HW1, train ≤10-31, test 11-02..04): test48 hm0 17 → hm4 18 → hm4c3 15 /301. Date-CV dev145:
  F1 95, hm0 95 → hm4 96 (α.75) /815. **No gain** when tested on later dates.
- Random 5-fold CV (HW2, 193 clips): rc0 123 / 122 (s1 / s7) → rh4 109 / 127 → rh4sp 86 / 107 /1116.
  Self-computed paired vs F1 (112): rh4sp s1 −26 [−49,−3], s7 −5 [−25,+15]; rh4 s1 −3 [−22,+17], s7 +15 [−5,+37].
  The win is from home data + spoken-form targets ("eighty five percent"), and is seed-fragile (s1 vs s7
  differ by 21 errors). TW1 torch replicate: rh4sp 201/2232 (9.01).
- conversation/real117 add-or-remove ablation, 131 vs 262 open-vocab, 39 vs 78 real, scale1/scale2: **not in
  readable folders** (semg_pat_scale1*, semg_oct1_scale1/2 denied). No learning curves found in s3v34.

## c) Breakdowns

Per condition, F1 plain (delivered): s3_test 0.59 · OOV50 3.51 · test53 6.65 · test57 7.44 · in-home test48
5.65 · in-home all193 10.04 · dev145 11.66 · real117 (CV-proxy ctrl soup) 6.57. Tianyu's home groups (in
hcmp.py: all, ≥6 words, ≥10 words, "percent" clips) — I could not run his script (needs denied worktree).

Seen vs unseen words, in-home 193 (self-computed; "seen" = in any train transcript incl. v3.4, plus the fold's
home train for rh4*; word counted wrong if not aligned as a match):
F1: seen 76/971 (7.8%), unseen 20/145 (13.8%). rc0 s1: 85/971 vs 19/145. rh4sp s1: seen 50/999 (5.0%), unseen
19/117 (16.2%); s7: 65/999 vs 24/117. → home data cut errors on seen words; unseen-word error barely moves.

Start vs end (193 clips, clips with first / last ref word wrong): F1 10 / 24; rc0 s1 14 / 24; rh4sp s1 8 / 14,
s7 10 / 19; avh4 AV s1 13 / 26. End errors ~2.4× start errors for F1; many are a dropped final "percent"
(home_eval_v1/diff_F1_rh4sp1.txt: rh4sp1 fixed 28 F1 clips, e.g. "ninety percent" → "ninety").

AV ablations (D3, test57): avphone_none zeroed audio → 100% WER, shuffled audio 27-31%; avphone_rms zero 8-13%
(s1, s42) but 100% (s7); V-only decode of AV weights 7.4-10.2%. AV models lean on audio. HW3 on in-home: AV
worse than V (129 vs 112 errors s1 chain).

## d) Tianyu's best current number per test set (offline only; no streaming result readable)

| test | best plain (no LM) | best with LM |
|---|---|---|
| test53 | 6.07 single seeds (D2 v34 s3/s7 α.75, 21/346); best soup 6.65 | 4.34 (15/346) D1 wfus+Qwen2.5-3B "both", val-tuned on F1 |
| OOV50 | 1.32 (3/228) single seed D2 ctrl s42 α1.0; best soup 3.07 (D2 v34) | — |
| s3_test | 0.59 (1/169) everywhere | — |
| test57 | 4.41 (16/363) single seed D2 v34 s7 α.75; best soup 4.96 (18/363) D2 v34; AV 4.32 seed-pooled (D3, uses audio) | 4.13 (15/363) D1 same row |
| in-home test48 | 4.98 (15/301) HW1 hm4c3 soup | — (not run on test48) |
| home random CV 193 | 7.08 (79/1116) rh4sp s1 chainv; 2-seed pooled 8.55 | F1 chain+rerank 7.26 (81/1116); App 7.53 (84) |
| real117 CV | 6.42 (44/685) D2cv v34 soup | 5.84 (40/685) D2cv chain |
| streaming (any) | not found (semg_pat_s3stream_*, stream2c*, usr2stream* denied) | |

Cautions: D1 best row is one of 48 rerank configs; pick was on val but the test CI crosses 0. Home CV results
are 1-2 seeds and seed spread (~20 errors) is as large as most effects.
