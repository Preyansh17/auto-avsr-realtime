# PLAN

## 1. Plan after new patient data (2026-10-21)

Status: **proposal, nothing implemented or submitted.** Responds to the user's note that semg1 gets more data this week/month and two more patients exist, at `/scratch/th3482/Dysarthric_ASR/data/patients` (read-only for us, see memory `th3482-read-only`; all outputs go to `/scratch/pa2753`).

### 1.1 What is actually in the tree (inspected 2026-10-21 via ssh torch)

| patient | condition | session(s) present | takes | roles in `splits/combined_v5` |
|---|---|---|---|---|
| semg1 | post-stroke dysarthria (severe) | 2026-10-01_w50s350 only; old legacy/legal in `LipVideoData` | 349 used | s1_train/val/test/oov 240/30/30/49; old_legal 238/30/30; old_legacy 76/10/10 |
| semg2 | Parkinson's (milder) | 2026-10-01_w50s350; 2026-10-16_openvocab350; 2026-10-21 Convey (34 clips) | 350 + 252 + 34 | s2 240/30/30/oov50; s2ov 189/25/38; s2conv_train 26, s2conv_heldout 8 |
| semg3 | post-laryngectomy, weak voice, mouth moves normally | 2026-10-15_w50s350 (+ Rainbow, 6) | 350 + 6 | s3 240/30/30/oov50; clickduck_v4 (`s3cd_*`) is the current audio variant |

- **The "2 more patients" (semg2, semg3) are already ingested, preprocessed and split.** Our ASR work to date used semg1 only. Nothing in `_incoming/` yet, so the **new semg1 data has not arrived**.
- Same positions = same role across patients, so pooling has no sentence leakage (`w50s350_v1/README.md`). OOV50 = positions 301-350, never trained on.
- Latest split root: `splits/LATEST_combined` -> `combined_v5`. Scoring convention: hyphens count as spaces (from 2026-10-18).

### 1.2 Already closed: do not retry

- Higgs synthetic augmentation on semg1 Whisper/Nemotron and TORGO: null (`asr_aug/README.md`, `asr_aug/torgo/README.md`). No more ratios/seeds on the 40-sentence test.
- Higgs TTS finetune similarity (S/K/R/RS): settled; reference choice not worth tuning.
- Nemotron LR schedule: corrected schedules do not beat old `noam` (flat 1e-5 11.21, cosine 1e-4 10.76, old 10.61; `revoice/README.md` amendment 3).
- CarelessWhisper sweep (memory): settled at 32.29%.
- Caveat on every old number: Whisper decode-prompt mismatch and Nemotron effective LR 1e-6 (memory `pre-20261020-recipe-bugs`). Fixed Whisper recipe is **worse** on semg1 (R_lt 11.06 vs legacy 7.43).

### 1.3 In flight (finish first; they use the same quota)

Re-voicing augmentation (`asr_aug/revoice/README.md`): Whisper V1_lt vs R_lt seeds 4-10 (primary), V1 legacy vs legacy R (secondary), Vall_lt seeds 4-6, Nemotron V1 seeds 1-3. Job status unverified since the Oct 21 log. Pass/fail is pre-registered there. Rule: if it is null, the TTS-augmentation line is closed for all patients (item F below stays dropped).

### 1.4 Proposed items

Each item: tests / expected effect / cost / pass criterion. All use the same shared WER harness and splits above; checkpoints selected on val WER, not val loss.

**A. Data audit of semg2/semg3 for audio ASR (no GPU, ~1 h).**
Tests: wav exists and is non-silent for every row of s2*, s3cd_*, s2ov_*, s2conv_*; counts match the table; semg3 click-duck audio vs click-mute v2 (v2 cuts late syllables). Effect: avoids training on broken audio. Pass: all rows resolve, per-role counts match 1.1, SNR/duration summary written to `/scratch/pa2753/multi_patient/audit.md`.

**B. Zero-shot baselines per patient (Whisper large-v3, Nemotron-0.6b; ~1 GPU-hour).**
Tests: headroom per patient on val/test/OOV50 with no finetuning. Effect: none on WER; sets the floor. Pass: table of 3 patients x 2 models x {val,test,oov}. Expect semg3 (weak voice) to be the worst for audio; if zero-shot WER > ~80% there, audio-only finetuning for semg3 is flagged low-value and item E gets priority.

**C. Per-patient finetune, frozen recipe (semg2 and semg3; ~12 Whisper + 6 Nemotron runs, ~15 GPU-hours).**
Tests: does the semg1 best recipe transfer to the other two patients. Recipe: Whisper large-v3 as used for semg1 (decision Q2 below on legacy vs fixed prompt); Nemotron `noam`. Seeds 1-3 (Whisper 1-6 if budget allows). Expected effect: large drop vs zero-shot on semg2 (milder), smaller on semg3. Pass: finetuned test WER below zero-shot by more than the seed sd (R sd ~1.5 pp on 40 sentences); report val/test/OOV50 separately. Secondary: s2ov (open vocab) trained and tested on its own split.

**D. Pooled vs per-patient (the main new question; ~1-2 GPU-days).**
Tests: train on s1+s2+s3 train rows (720 clips) vs each patient alone; evaluate each patient's own test. Effect: pooling should help the data-poor, shared-vocabulary setting (same 50 words) and help OOV the most; could hurt semg1 (most severe). Pass (set before running): pooled beats per-patient on a patient only if paired sentence-level bootstrap 95% interval lies below 0 and the effect >= 3 pp (the effect size our power supports). Add a leave-one-patient-out run (train on two, test third) to measure transfer to a new patient.

**E. Video / AV on semg3 and semg2 (existing Emformer AV model; ~1-2 GPU-days).**
Tests: the original "do videos help" question, now with a patient whose audio is weak. Compare audio-only baselines (B/C) against the existing AV Emformer RNN-T and video-only on the same splits. Effect: AV > audio-only most on semg3. Pass: AV test WER below the best audio-only WER on semg3 with non-overlapping paired-bootstrap interval. Cost depends on the preprocessing status (semg3 processed v1 exists).

**F. Synthetic augmentation for semg2/semg3: dropped unless 1.3 shows a clear gain.** Would need a per-patient Higgs adapter (about 25 min each) and the clean-split rule (exclude ASR val/test from TTS training). Not planned.

**G. New semg1 data (when it lands).** Checked 2026-10-21 after the user said semg1 "has more data now": `semg1/sessions/` holds one session (2026-10-01_w50s350, last modified Oct 18); `_incoming/` is empty; nothing under `/scratch/th3482` I can read is newer than Oct 19 for semg1. So either the new session is not copied yet, or "more data" means the Oct 18 consolidation of old sessions (legacy 96 + legal 298 + oct1 349 takes) with the oct1 session. Open question 3 asks which.
Step 0 (no GPU): ingest per `README.md` "Adding a new session" (we do not own the tree, so ask th3482 or work from a read-only link); build a new split version; confirm sentence overlap with existing semg1 train/test. Step 1: **freeze the recipe and the evaluation protocol in writing before touching the new data.** Step 2: treat the new session as a fresh held-out test (different day) to check whether the old 40-sentence results generalize; train on old, test on new, then train on old+new. Effect: more reliable semg1 numbers (current test is 40 sentences, R sd 1.5 pp). Pass: report both; a gain claim needs the pre-registered interval rule from the earlier studies.

**H. Result write-back (continuous).** Append each outcome to `asr_aug/README.md`-style records and to `PLAN.md`, including negatives.

### 1.5 Suggested order

A -> B -> (in-flight re-voicing results) -> C -> D -> E; G as soon as data arrives (do the ingest audit even before training). Run-legal-first rule is old (legal split); here the first split is w50s350 test+OOV50, with the merged `combined_v5` views used only after per-patient results validate.

### 1.6 Open questions (need your answer before I start)

1. **Scope.** Is the target now per-patient models, one pooled model, or both (D covers both)? And is audio-only still the focus, or should AV (E) be in this round?
2. **Whisper recipe.** New runs on semg2/3: legacy prompt (best semg1 numbers but known mismatch) or fixed `lang_task` (correct, worse on semg1 R)? I lean towards running both on one patient first. Your call.
3. **semg1 new data.** Expected date, sentence set (same 50-word set, open vocab, or new), and where it will land (`_incoming/` under th3482, or somewhere we can read)? I will not write under th3482.
4. **semg3 audio.** Use clickduck_v4 as current, correct? Is audio-only for semg3 worth training at all, or video-first?
5. **Budget and queue.** Account and GPU budget for roughly 3-4 GPU-days; /scratch is at about 1.2 TB of 5 TB after the cleanup.
6. **Convey and Rainbow clips.** Keep them as test-only (s2conv_heldout, s3_rainbow), or also use s2conv_train in training? Default: test-only.

## 2. Decisions and queued jobs (2026-10-23)

Decisions (user): per-patient AND pooled; audio only; semg3 deferred; diagnose legacy-vs-fixed Whisper prompt first; all jobs to finish by 11:00 on 2026-10-23 (assumed).
Data: `asr_aug/multi_patient/make_labels.py` -> `/scratch/pa2753/multi_patient/{labels,root}`. s1 = semg1 oct1 session only (not split_v1 merged), s2 = semg2, pool12 = s1+s2 train (480). Val/test/oov per patient.
Queued on `h200_tandon` / `torch_pr_39_tandon_advanced` (only reachable queue; l40s_public starts after 10-24, a100_tandon 13:52 today). IDs in `/scratch/pa2753/multi_patient/jobs.txt`:
- 20692557 array: R_lt seeds 4-10 re-decoded with `--prefix sot_sot` (closes the 2x2 prompt diagnosis).
- 20692558: zero-shot Whisper large-v3, s1/s2 val/test/oov.
- 15 finetunes (3 lanes + 3 pooled lanes): s2 {lang_task, legacy} x seeds 1-3, s1 lang_task x 1-3, pool12 {lang_task, legacy} x 1-3.
Not queued: Nemotron (no time), s1 legacy (existing numbers use a different label set), semg3, AV.
Risk: if the h200_tandon queue does not start these before ~08:00, the 11:00 deadline will be missed.


## H. Old -> Oct 1 semg1, does Higgs synthetic data help? (frozen 2026-10-23, before any result)
Recipe: Whisper large-v3 full FT, lang_task prefix, lr 1e-5, 30 ep, val-WER selection on s1_val (`asr_aug/whisper_oct1.sbatch`).
Eval: s1_val (selection), s1_test, s1_oov (clean for ASR and for the Higgs adapter, trained on old data only). Best + last ckpt.
Arms (`make_mix_oct1.py`), 5 seeds each (1-5): O, N, ON; OS, NS, ONS = + round(0.5*n_real) kept synthetic (half pool A/B,
pool sentences equal to any s1 val/test/oov sentence dropped; 2 of s1_oov overlapped the pools).
Primary contrasts (paired, two-level bootstrap seeds->sentences, Holm over 3 pairs x test/oov): OS-O, NS-N, ONS-ON.
"Helps" = CI upper bound < 0 on s1_test or s1_oov WER. Secondary: O vs ON (value of new real data), best vs last.
Known limits: pool text is old-vocabulary (7 of 50 s1_train words absent); 5 seeds ~ underpowered for <3pp effects.

### H results (2026-10-24; 30/30 jobs done, seeds 1-5, `asr_aug/report_oct1.py`, runs in `/scratch/pa2753/asr_aug/runs/oct1_*`)
WER %, mean over seeds, val-selected ckpt (test / oov): O 73.7/81.3, OS 61.5/66.5, N 6.4/31.0, NS 6.3/26.5, ON 7.0/27.4, ONS 7.6/21.4.
Paired diff (CI, Holm p): OS-O oov -14.8pp [-23.4,-7.0] p=0.003 (only pass); ONS-ON oov -6.0 [-11.3,-1.1] p=0.075;
OS-O test -12.2 [-25.0,+1.4] p=0.31; NS-N oov -4.6 [-11.0,+1.6] p=0.46; NS-N test -0.1; ONS-ON test +0.6.
Last ckpt: same picture (OS-O oov -16.3 p=0.015; ONS-ON oov -4.3 [-9.2,+0.2] p=0.25).
Verdict under the frozen rule: synthetic helps only when no Oct 1 real data is present (domain gap; old model knows none of the Oct 1 sentences).
With Oct 1 train, test is ~6-7% (floor), no synthetic effect. oov: trend -4 to -6pp, not confirmed after Holm.
Caveats: 30 test / 49 oov sentences; O/OS test sd 5-9pp; pool vocab old-domain (67 of 94 oov words covered).
Open: more seeds (6-10) for ON/ONS/N/NS on oov, or synthetic text covering Oct 1 vocabulary (exclude exact val/test/oov sentences).
Extension (2026-10-24, user "continue"): seeds 6-10 for N, NS, ON, ONS submitted (20 jobs 20836615-20836635, torch_pr_39_general, 4 dependency lanes; ids in `/scratch/pa2753/asr_aug/jobs.txt`). Not pre-registered as a replacement: report seeds 1-5, 6-10 and pooled 1-10 separately; the pooled oov contrasts (NS-N, ONS-ON) are the test, same Holm rule.

### H results, 10 seeds (2026-10-25; `asr_aug/report_oct1.py` now seeds 1-10 for N/NS/ON/ONS, 1-5 for O/OS)
Val-selected ckpt, mean WER test/oov: N 7.0/30.7, NS 7.3/25.5, ON 7.3/29.7, ONS 8.3/22.0 (O 73.7/81.3, OS 61.5/66.5 unchanged, 5 seeds).
Paired diff (CI, Holm over 6): ONS-ON oov -7.7pp [-12.6,-3.3] p=0.003 (pass, upper<0); OS-O oov -14.8 p=0.003 (pass);
NS-N oov -5.2 [-9.2,-1.3] raw p=0.013, Holm p=0.050 (CI excludes 0 but Holm borderline); all test diffs null (ONS-ON +1.1, NS-N +0.3, OS-O -12.2 p=0.23).
Last ckpt: OS-O oov -16.3 Holm 0.015; ONS-ON oov -5.7 [-9.6,-1.8] Holm 0.020; NS-N oov -3.3 [-7.6,+1.1] Holm 0.42 (not sig); tests null.
Verdict: synthetic reduces oov WER with and without old real data (ONS-ON confirmed at 10 seeds; NS-N CI excludes 0 for best ckpt only); no test effect (floor ~7%).
Caveat: O/OS 5 seeds and 60-80% WER (domain gap, cause unverified); seeds 6-10 were added after seeds 1-5 looked borderline (not pre-registered as replacement).

### H2. 2-fold oov-text synthetic (pre-registered 2026-10-24, before any fold training)
Question: does synthetic speech whose *text is the oov sentence set* (caregiver-known target vocabulary) help oov WER?
Exact oov text as synthetic input would train on the eval text, so: the 49 unique s1_oov sentences are split into folds A (25) / B (24)
(`make_folds.py`, seed "oov-2fold"). Higgs adapter B_r64 ep8 (old data only) synthesizes fold X text: 4 refs x 3 seeds
(~300 / 288 clips), duration+silence filter only (`filter_fold.py`). Arms NF, ONF = real (N or O+N) + min(0.5 x n_real, pool)
fold-X clips, no pool A/B; trained on fold X, **scored only on oov rows whose sentence is in the other fold**; swap X.
Seeds 1-5 per (arm, fold). Comparators (same oov rows): N, ON (no synth) and NS, ONS (generic synth). Fold-pooled oov WER
per seed, paired two-level bootstrap (seeds, sentences); primary NF-N and ONF-ON; Holm over those 2; "helps" = CI upper < 0.
Secondary: NF-NS, ONF-ONS (does targeted text beat generic). test/val reported unconditional. Caveat: same-domain
sentences share words ("can i", "i need") across folds, which is the intended transfer being measured; 24-25 sentences/fold is small.

### H2 status (2026-10-25)
Fold clips filtered (`filter_fold.py`; fixed dedup key prompt_id->audio_path, which had collapsed 300 clips to 25): foldA 292 kept/300, foldB 279/288.
20 jobs submitted (NF/ONF x fold A/B x seeds 1-5, torch_pr_60_tandon_priority, l40s_public, ids 20919428-20919454, `/scratch/pa2753/asr_aug/jobs.txt`).
Analysis: `asr_aug/report_h2.py` (untested until runs finish; run on torch with whisper_asr python).

## 3. Tianyu's track vs ours, and remaining plan (rewritten 2026-10-26 after reading the whole page)
Full transcription: `docs/investigations/tianyu_notion_2026-10-26.md`. The first version of this section (2026-10-25) was
based on the top 4 images only and was wrong in places: Tianyu does run seeds (3) and intervals, has done semg2/semg3,
streaming, and a demo. Same split rows as ours (large-v3 zero-shot semg1 test30 85.2 on both).

### 3.1 Scoreboard (WER %, test30 / OOV)
| | Tianyu best | Ours best | gap |
|---|---|---|---|
| semg1 | 4.1 / 10.0 (encoder-only + old data; weight avg 4.5 / 12.4, vote 3.9 / 10.3) | 7.0 ± 2.5 / 22.0 ± 2.8 (full FT N / ONS, 10 seeds) | behind on both, ~12 pp on OOV |
| semg2 | 0.6 / 2.7 (L3 full FT + zero-shot Higgs); Nemotron + both Higgs 3.0 / 2.1 | 0.6 / 5.7 (legacy prefix) | behind ~3 pp on OOV |
| semg3 | 0.59 / 4.24 (USR 2.0 lip reading + video aug + old semg1, α=0.75) | none | not started |
| semg2 open-vocab (s2ov_test, 38) | 1.6 (Whisper enc-only + synthetic, 12-model weight avg; Nemotron + synth 5.7; untrained L3 49.6 / Nemotron 70.3) | none | not run |
| semg3 open-vocab (s3ov_test, 53) | 6.7 lip reading (both sentence sets, 3 seeds); streaming 0.64 s 11.4 | none | not started |
| streaming | semg1 9.7 / 16.4 at 1.04 s; semg3 1.97 / 5.12 at 1.28 s; Mac/iPhone demo | patient: none (merged split only) | behind |
| TORGO | real 20.6, hybrid 18.5 (Whisper-medium, single runs) | Nemotron sentences 20.05 ± 0.14 on a harder text-disjoint split | about level |

### 3.2 What Tianyu has already closed (do not redo)
encoder-only vs full FT vs LoRA, lr 5e-6 / 1e-5 / 2e-5, 30 vs 60 epochs, Adafactor, large-v2, first/last 16 layers,
add TORGO, drop old recordings, synthetic pool 512 vs 20k, zero-shot vs fine-tuned Higgs, weight averaging, voting,
data scaling (flat by 60-180 sentences), cross-patient transfer, AV-HuBERT / Auto-AVSR / Parakeet / Canary / Qwen2-Audio /
Granite zoo, semg3 audio (32.5 / 61.8, useless) vs lips (2.4 / 11.8), streaming chunk sizes.
This drops my earlier T3 (find the patient set: same split), T4 (semg3 audio baseline: done, video wins) and T5 (latency: done).

### 3.3 What is left that Tianyu has not done (ordered)
Re-read of the page 2026-10-28: open-vocab test results added for semg2 (s2ov) and semg3 (s3ov), see the transcription section 6.
Each one is grounded in a gap the page states or a result it shows.
0. **Benchmark nvidia/nemotron-labs-unified-asr-0.6b (user request 2026-10-28; run first, ~2 GPU-h).** Released on
   HF 2026-10-27: Unified FastConformer-RNNT, 600M, 25 languages incl. English, one checkpoint for offline and buffered
   streaming (latency = chunk + right context, 2.08 s down to 0.16 s), language-ID prompt (`target_lang="en"`),
   punctuation and capitals. NVIDIA ships inference only so far; the card names NeMo Speech 3.1.0.
   - Step 1, zero-shot: offline, and streaming at 1.12 s (5.6/0.56/0.56) and 0.56 s (5.6/0.16/0.40), on s1/s2
     val/test/oov (shared role rows, `score_shared.py` normaliser). References: zero-shot large-v3 (s1_test ~85%) and
     zero-shot nemotron-speech-streaming-en-0.6b (our current Nemotron base), same rows.
   - Step 2, only if step 1 runs: try fine-tuning on s1+s2 train with our Nemotron recipe. This needs a NeMo training
     path for the unified model, which the card does not provide.
   - Also note: NeMo Speech 3.0 adds GPU phrase boosting for RNNT/TDT, a biasing method we have not tried (item 1).
   - Env: new `/scratch/pa2753/envs/nemo3` (built on a CPU node); `nemo_asr` (NeMo 2.7.3) is left untouched.
   - 2026-10-28: release 3.0.0 cannot pass the language prompt to its dataloader ("Unknown prompt key: 'None'"), so the
     benchmark runs on NeMo main = 3.1.0 (`envs/nemo31`, user-approved) on a uv-managed Python (the system 3.12 lacks
     Python.h, which Triton needs). Added `s2ov_test`, Tianyu's semg2 test-open, for a direct zero-shot comparison.
   - **Step 1 result (2026-10-28, zero-shot, jobs 21290573/21290574, NeMo 3.1.0+040574f, `target_lang=en`;
     hyps in `/scratch/pa2753/unified/out/`).** WER %:
     | model / mode | s1_test | s1_oov | s2_test | s2_oov | s2ov_test |
     |---|---|---|---|---|---|
     | unified, offline | 97.6 | 100.0 | 33.7 | 45.6 | 68.4 |
     | unified, streaming 1.12 s | 96.5 | 98.7 | 36.1 | 45.2 | 75.1 |
     | unified, streaming 0.56 s | 98.8 | 99.1 | 56.2 | 55.7 | 81.0 |
     | nemotron-speech-streaming-en, offline | 97.6 | 100.0 | 42.0 | 45.2 | 73.8 |
     | Tianyu, untrained (s2ov_test only) | | | | | L3 49.6, Parakeet 52.4, Nemotron 70.3 |
     - semg1: both NeMo models output nothing for most clips (unified: 27/30 s1_test and 49/49 s1_oov empty). The audio
       is fine (16 kHz mono, similar level to s2), so this is the RNNT models emitting blanks on severe dysarthria.
     - semg2: unified beats the old Nemotron offline on s2_test (33.7 vs 42.0) and s2ov_test (68.4 vs 73.8). It is
       still far from usable zero-shot, and worse than Tianyu's untrained Whisper L3 on s2ov (49.6).
     - Our old-Nemotron s2ov_test 73.8 vs Tianyu's untrained Nemotron 70.3: close; the gap fits a different normaliser.
     - Verdict: zero-shot it is not a better base for semg1. Step 2 (fine-tune) is the only way it could matter; the
       card gives no training recipe.
   - **Step 2 design (pre-registered 2026-10-28, before any fine-tune result).** NeMo 3.1 does have a training path
     (`EncDecRNNTBPEModelWithPrompt` + Lhotse prompt-index dataset, `lang_field: source_lang`), so we fine-tune with
     `asr_baselines/nemotron_finetune.py` unchanged. Code: `asr_aug/unified/{make_ft_manifests.py,ft.sbatch}`.
     - Arms: U = unified, N = old `nemotron-speech-streaming-en-0.6b`. Both trained in the nemo31 env, so only the base differs.
     - Data: the E2 real data (old_legacy + old_legal 314, s1_train 240, s2_train 240 = 794 clips; `source_lang=en`).
       Val = s1_val + s2_val (60), used for best-WER checkpoint selection only.
     - Recipe, same for both: full fine-tune, batch 2 x accum 2, warmup_flat lr 1e-5 (200 warmup steps), 60 epochs,
       speed perturb, SpecAugment defaults, seeds 1-3.
     - Eval: offline on s1/s2 test, oov, and s2ov_test. U also gets streaming at 1.12 s as a secondary.
     - Primary read: the seed mean of U vs N on s1_test, s1_oov, s2_test, s2_oov. "U better" needs all 3 U seeds below the
       N seed mean on a set, with the mean gap over 2 pp. Otherwise call it a tie. Context bars: the Whisper E2 soup and
       Tianyu's numbers (3.1). We do not expect an RNNT base to beat the Whisper encoder-only recipe on semg1.
     - **Amendment 1 (2026-10-28, after 1-epoch smoke runs on 80 clips only, before any full run):** add
       `--freeze-bn-stats` to both arms. The smoke run without it wrecked unified (s2_test 33.7 -> 71.0, many empty hyps)
       while barely moving the weights (median rel change 1e-4); conv-module BatchNorm running stats had drifted 70-150%
       at batch 2. With frozen BN stats the same smoke run gives s2_test 20.7 (unified) and 36.7 (old Nemotron).
       Env fixes found by the smoke runs: nemo31 needs `numba-cuda` 0.30.4, numpy pinned to 2.3.5 (numba-cuda uses
       `np.row_stack`), and the env's own nvJitLink 13.4 preloaded (the system 13.3 one is "outdated" for NVVM 13.4).
       The step 1 zero-shot numbers were made before the numpy pin; not re-run.
     - **Amendment 2 (2026-10-29, no full-run result read):** HPC auto-cancelled unified seed 1 after 2 h for 46.5%
       mean GPU utilisation (cancel threshold 50%); it was at epoch 36, no eval had run. Both arms rerun as batch 4 x
       accum 1 (same effective batch 4 and optimizer-step count; BN stats are frozen, so the per-step batch only
       changes gradient noise), 8 CPUs and 8 loader workers. All six runs restarted from scratch.
     - **Amendment 3 (2026-10-29, no full-run result read):** batch 4 still sampled at 42% mean GPU (36 samples over
       3 min, L40S, epoch 6), and the six single-seed jobs queued behind the per-user GPU cap. Recipe unchanged; the
       three seeds of each base now train side by side on one GPU (`ft.sbatch SEEDS="1 2 3"`, 16 CPUs split across
       seeds, starts staggered 90 s). Jobs 21322988 (unified) and 21322989 (nemotron_en); the earlier six were cancelled
       and their run dirs deleted.
     - **Preemptible GPUs (2026-10-29, infrastructure only, no recipe change):** HPC docs: `--comment="preemption=yes;
       [preemption_partitions_only=yes;]requeue=true"`, no `-p`; preemptible after 30 min, requeued in place. B200 only
       works from the nemo31 env (sm_100); whisper_asr (torch 2.5.1) has no B200 kernels, so Whisper jobs add
       `--constraint="l40s|a100|h100|h200"`. Both trainers now resume a requeued run: Whisper `--resume` (newest
       complete HF checkpoint; torch.load guard lifted for own checkpoints) and Nemotron `--resume-ckpt auto` (rolling
       .ckpt every 2 epochs + an RNGState callback; atomic best .nemo); launchers append logs and skip training after
       `train_done`. Kill-and-resume test (`asr_aug/unified/test_resume.sbatch`, jobs 21376761 / 21382997, A100): the
       resumed run is as close to an uninterrupted one as two uninterrupted runs are to each other (Whisper best
       weights max |diff| 1.73e-4 vs 1.78e-4; Nemotron final 1.34e-3 vs 1.40e-3). Bit-exact resume is not possible
       (two uninterrupted runs already differ), so a preempted seed is an equivalent, not identical, continuation.
   - **Step 2 result (2026-10-29, jobs 21322988 / 21322989, offline, val-selected best .nemo, seeds 1-3).** WER %,
     seed mean (seeds):

     | set | U = unified | N = old nemotron_en | rule (all U < N mean, gap > 2 pp) |
     |---|---|---|---|
     | s1_test | **6.31** (6.51, 5.92, 6.51) | 9.86 (8.88, 10.65, 10.06) | **U better** (gap 3.55) |
     | s1_oov | 27.21 (26.91, 28.25, 26.46) | 28.85 (26.91, 30.04, 29.60) | tie (gap 1.64) |
     | s2_test | 0.59 (0.59 x3) | 0.79 (1.18, 0.59, 0.59) | tie (gap 0.20) |
     | s2_oov | **4.68** (3.95, 5.70, 4.39) | 7.31 (7.89, 5.26, 8.77) | **U better** (gap 2.63) |
     | s2ov_test (secondary) | 43.32 (43.88, 42.19, 43.88) | 43.74 (43.04, 41.77, 46.41) | tie |

     - Unified is the better RNNT base: it wins s1_test and s2_oov and ties the rest. Fine-tuning takes it from 97.6 to
       6.3 on s1_test (zero-shot, step 1).
     - Against Whisper (context only, not like-for-like: Whisper E2 also trains on 397 Higgs clips). Unified single seeds
       beat Whisper E2 single seeds on s1_test (6.31 vs 7.57), but are far behind on s1_oov (27.2 vs 15.2; E2 soup 8.07).
       Unseen semg1 words remain the RNNT weakness. On semg2 the two are close (s2_oov 4.68 vs 2.63; E2 soup 1.75).
     - s2ov_test 43 vs 68 zero-shot. Tianyu's 1.6 trains on s2ov_train, so it is not comparable.
     - Unified streaming at 1.12 s (secondary; crashed in-job because ft.sbatch did not pass the NeMo 3.1 checkout,
       fixed and rerun as job 21388126 on B200). Seed means vs offline: s1_test 8.88 vs 6.31, s1_oov 27.80 vs 27.21,
       s2_test 0.59 vs 0.59, s2_oov 5.85 vs 4.68, s2ov_test 43.88 vs 43.32. Streaming costs about 2.6 pp on semg1 test
       and 1.2 pp on semg2 oov, and is about even elsewhere. NeMo fell back from full CUDA graphs on B200 (warning
       only), which does not change the decoding result.
   - **Step 3 = v2, semg2 phone target (pre-registered 2026-10-29, user-approved, before any v2 result).** Bar is
     Tianyu's semg2 package `semg2_best_v1_20261029` (extracted without weights to `/scratch/pa2753/tianyu_semg2_best_v1`;
     his `tools/score.py --verify` = ALL MATCH). Phone bars, WER %: test-open38 8.13 (his Nemotron-en 3-seed soup, 80 ms)
     / 5.69 (1.04 s); conv34 5.88 (current App model, 80 ms); offline context: his Whisper 2.03 / 2.71.
     - Blocker: all three of his Higgs pools (5,378 clips under `runs/semg_oct1_likeness2/pool_v{3,5}`) are unreadable to
       us. So v2 starts real-only (v2r); a Higgs arm needs either his read access or our own semg2 Higgs pool (user's call).
     - Data v2r: s2ov_train + s2_train (189 + 240 = 429), val s2ov_val + s2_val (55); role files checked identical to his
       package CSVs. Recipe = step 2 unchanged (frozen BN, warmup_flat 1e-5, 60 epochs, batch 4, seeds 1-3, packed).
       Arms U2r (unified) and N2r (nemotron_en), jobs 21379643 / 21379644. Zero-shot rows on his sets: job 21379642.
     - Eval: `tianyu_eval.py` / `teval.sh`, his CSVs and scorer, sets val25, val30, test30, oov50, test-open38, conv34.
       U: offline + buffered streaming at 1.12 / 0.56 / 0.16 s latency (C0.56R0.56, C0.16R0.40, C0.08R0.08).
       N: offline + cache-aware 80 ms (70,1) and 1.04 s (70,13), his phone modes. NeMo 3.1 scripts, not his tracer, so
       streaming rows are close to but not identical with his pipeline; N2r at 80 ms is the in-pipeline reference.
     - Primary read: U2r vs N2r seed mean on test-open38 and conv34, U at 0.16 s vs N at 80 ms (and offline vs offline).
       Same "all 3 seeds below the other arm's mean, mean gap > 2 pp" rule as step 2. Beating Tianyu's bar is secondary
       and descriptive (his arm has Higgs data and a 3-seed soup, ours not yet); 1 word = 0.4 pp on test-open.
     - **Amendment 1 (2026-10-29, no v2 result read):** Tianyu granted read access to his Higgs pools; user asked to try his
       clips and ours. Arms, all on B200 (preemptible, resume verified by job 21376761), 3 seeds packed per job:
       U2r / N2r (real 429, 60 epochs; replace the L40S jobs 21379643/44) = 21383152 / 21383153;
       U2h / N2h (real + his 5,378 Higgs rows from the package train.csv, 11 epochs = his epoch count, ~16k steps) =
       21383154 / 21383156; U2o (real + our 1,751 kept semg2 Higgs clips from the stack study, 30 epochs, ~16k steps;
       text checked free of every eval sentence) = 21383157. No N2o: only unified is the candidate.
       2026-10-30: B200 queue estimated start Oct 31 16:33, so all five were cancelled before starting and resubmitted
       (same recipes, preemptible) by `--test-only` start estimate: U2r 21410746 / N2r 21410747 on H100; U2h 21410748 /
       N2h 21410749 / U2o 21410750 on L40S. Each compared pair shares a GPU type; e2 baselines also ran on L40S.
       2026-10-30 13:30: preemptible partitions preempt every ~30 min. A v2h epoch (4,356 steps) took 22 min (N2h) to
       ~37 min (U2h) with 3 seeds packed on L40S, so with CKPT_EVERY=2 neither ever wrote a resume .ckpt and every
       requeue restarted from scratch (8 restarts). Cancelled; dirs kept as *_v2h_seed*_preempted_20261030. Resubmitted
       one seed per job on H100 with CKPT_EVERY=1: U2h 21437279/21437281/21437284, N2h 21437280/21437283/21437285
       (seeds 1/2/3). U2h vs U2r is now same-GPU (H100); U2h vs U2o is H100 vs L40S (descriptive read anyway).
       N2r done (H100, 3 seeds): offline / 1.04 s look-ahead WER test30 0.59, oov50 1.46, test_open38 7.73,
       conv34 5.73; 80 ms look-ahead 1.18 / 1.61 / 9.76 / 11.46 (Tianyu phone 80 ms: 1.78 / 1.32 / 8.13 / 9.05).
       2026-11-01 results (3-seed means, WER test30 / oov50 / test_open38 / conv34; U2o seed 1 only, seeds 2-3 running):
         offline:  N2r 0.59/1.46/7.73/5.73  N2h 0.59/1.61/6.77/7.54  U2r 0.59/2.19/7.86/7.39  U2h 0.59/0.44/6.23/3.62
                   U2o(s1) 0.59/0.44/9.35/6.33
         ~80 ms:   N2r cache70_1 1.18/1.61/9.76/11.46  N2h 0.99/2.34/9.49/12.97 (conv sd 5.0)
                   U2r C0.08/R0.08 3.55/6.43/34.4/32.3  U2h 14.6/18.1/57.1/76.5  U2o(s1) 10.7/13.6/39.8/52.9
         ~1 s:     N2r/N2h cache70_13 = offline (70,13 is the model default)  U2r C0.56/R0.56 0.79/2.92/14.8/9.80
                   U2h 0.79/0.88/14.1/9.50
       Reads: (1) best offline = U2h (his synthetic helps unified offline: conv 7.39 -> 3.62, oov 2.19 -> 0.44), still
       behind Tianyu offline Whisper on test-open (6.23 vs 2.03). (2) unified does not stream well after our fine-tune:
       at ~1 s it is worse than old Nemotron at 1.04 s, and at 80 ms it collapses, worse with synthetic data. Our
       fine-tune trains at the full default context only (no --att-context-size / chunk randomisation), so low-latency
       modes are never trained. (3) best 80 ms system = N2r (old Nemotron real-only), within ~1.6-2.4 pts of Tianyu.
       Next candidate: streaming-aware fine-tune (multi-lookahead att_context sampling for nemotron_en; chunked
       training for unified).
     - **Step 4 (v3) pre-registration (2026-11-01, user: "Yes, plan it"; no v3 result read).** Diagnosis:
       (a) nemotron_en is already trained multi-lookahead: the checkpoint's att_context_size lists [70,13],[70,6],
       [70,1],[70,0] and the encoder samples one per training batch (uniform), exactly Tianyu's
       --nemo-att-context-probs 0.25x4. Its 80 ms gap to him is not a missing streaming objective.
       (b) unified is NOT: its att_chunk_context_size ([70] / [1,2,7,13] / [0,1,2,3,4,7,13]) and
       streaming_loss_weight 0.5 are stored in the config but never read by NeMo's training code (checkout 040574f),
       so every unified fine-tune so far trained full-context only. Explains its streaming collapse, worse with
       more steps (v2h).
       (c) Tianyu's phone model is a uniform weight soup of 3 seeds (7/1/42) of his recipe (package
       recipe/soup_info.json), not a single run; his seeds also use batch 2 x accum 2, cosine lr, wd 1e-3, his three
       Higgs pools at 50% sampling ratio.
       Arms:
       S (no training): uniform 3-seed soups (asr_aug/unified/soup.py) of N2r, N2h, U2r, U2h (U2o when done), scored
         with teval.sh. Read: soup vs its 3-seed mean, per mode.
       U3r / U3h: unified, recipe v2r (60 ep) / v2h (11 ep), --unified-stream-prob 0.5 (per batch: 50% full context,
         50% [70, chunk, right] uniform over the checkpoint's own lists), 3 seeds, one seed per H100 job, then soup.
         Everything else as U2r / U2h. Checkpoint selection stays on full-context val WER.
       teval.sh adds unified C0.08 R0 (80 ms, matching Tianyu's 80 ms look-ahead) to its modes.
       Reads (pre-registered): primary = U3 vs U2 (same recipe) at C0.08/R0, C0.08/R0.08, C0.56/R0.56 on
       test_open38 and conv34, 3-seed means; offline must not degrade by more than 1 WER pt on either. Unified
       becomes the low-latency candidate only if U3 (or its soup) beats N2r / N2r-soup at matched latency
       (unified C0.08/R0 vs nemotron_en cache70_1). Single seeds are not read (seed sd up to 5 pts at 80 ms).
       Jobs: smoke 21607107 (L40S); soups 21607108 (A100); U3r seeds 1/2/3 = 21607111/21607114/21607120,
       U3h = 21607113/21607118/21607123 (H100, afterok on the smoke).
       Update 2026-11-01 20:10: smoke training passed (log prints the streaming-training line; [best] saved) and its
       teval decoded every mode incl. C0.08/R0 before a preemption, so the smoke was cancelled and the U3 jobs were
       resubmitted without the dependency and on "a100|l40s|h100" (H100 estimate was Nov 2-3): U3r 21611021/21611023/
       21611026, U3h 21611022/21611025/21611027. Fix: a requeued soup job skipped teval when any scores.json existed,
       leaving modes missing; tianyu_eval.py now skips per mode instead, and soup2 21611000 (SEEDS_TOO=1) fills
       C0.08/R0 for the U2r/U2h soups and their seeds.
       Arm S results (soup, WER %; test30 / oov50 / test_open38 / conv34; 3-seed mean in brackets for test_open38 / conv34):
         N2r offline 0.59 / 1.75 / 8.13 / 4.98 [7.73 / 5.73]; cache70_1 0.59 / 2.63 / 8.94 / 9.50 [9.76 / 11.46].
         N2h offline 0.59 / 0.88 / 5.69 / 6.33 [6.77 / 7.54]; cache70_1 0.59 / 2.19 / 10.16 / 9.95 [9.49 / 12.97].
         U2r offline 0.59 / 1.75 / 7.32 / 6.79 [7.86 / 7.39]; C0.56/R0.56 1.18 / 2.63 / 14.63 / 10.41 [14.8 / 9.80];
           C0.08/R0.08 3.55 / 4.82 / 30.49 / 31.67 [34.4 / 32.3].
         U2h offline 0.59 / 0.44 / 5.28 / 2.71 [6.23 / 3.62]; C0.56/R0.56 0.59 / 0.88 / 12.60 / 9.95 [14.1 / 9.50];
           C0.08/R0.08 19.53 / 14.91 / 56.10 / 71.49 [57.1 / 76.5].
         C0.08/R0 (80 ms, soup2 21611000): U2r soup 4.73 / 9.21 / 36.59 / 33.48 [36.45 / 34.84];
           U2h soup 5.33 / 12.28 / 46.34 / 71.95 [47.29 / 68.18]. These 3-seed means are the U2 side of the U3 read.
       Read: the soup helps offline and at 80 ms cache-aware on conv34 (N2r 9.50 vs 11.46; N2h 9.95 vs 12.97), mixed on
       test_open38. Descriptive vs Tianyu's 80 ms phone bar (8.13 / 9.05): N2r soup cache70_1 is behind on test_open38 by
       0.81 (about 2 words) and on conv34 by 0.45. U2h soup offline (5.28 / 2.71) beats his phone 1.04 s (5.69 / 8.14)
       and ties his offline Whisper on conv34 (2.71). Unified at 80-160 ms remains far off until U3 (U2r C0.08/R0 conv34 34.8 vs N2r cache70_1 11.5), and the
       soup does not rescue it there. U3 started 2026-11-01 ~22:15 (U3r seeds 1/2, U3h seed 1 running; rest queued).
       **U3 result (2026-11-02, all 6 seeds done; 3-seed means, test_open38 / conv34, U2 mean in brackets):**
         U3r offline 6.37 / 5.13 [7.86 / 7.39]; C0.56/R0.56 13.68 / 11.61 [14.8 / 9.80];
           C0.08/R0.08 25.88 / 25.19 [34.4 / 32.3]; C0.08/R0 27.24 / 22.77 [36.45 / 34.84]; C0.16/R0.4 17.21 / 11.91.
         U3h offline 6.10 / 3.77 [6.23 / 3.62]; C0.56/R0.56 11.79 / 8.90 [14.1 / 9.50];
           C0.08/R0.08 65.85 / 71.95 [57.1 / 76.5]; C0.08/R0 45.12 / 50.98 [47.29 / 68.18] (seed sd 10-21 at 80-160 ms;
           seed 3 collapses: 56.9 / 69.2 at C0.08/R0).
       Reads (pre-registered): streaming training helps U3r at 80-160 ms (-8.5 to -12.1 pts, every gap over 2 pp, seed sd
       under 3) and offline does not degrade (it improves: 6.37 / 5.13). At 1.12 s it is a tie (-1.1 / +1.8). U3h is
       unstable at 80-160 ms (gaps run both ways, sd up to 21), tie offline. Gate: unified does NOT become the
       low-latency candidate: U3r C0.08/R0 27.24 / 22.77 vs N2r cache70_1 9.76 / 11.46 (soup 8.94 / 9.50), about 2x
       worse at matched 80 ms. Soup of the U3 arms (soup3 21652499) pending, per the pre-registration ("U3 or its
       soup"); a soup is unlikely to close a 2x gap. Low-latency candidate stays nemotron_en (N2r soup).
       soup3 21652499 (U3 soups, test_open38 / conv34): U3r soup offline 6.50 / 5.88; C0.56/R0.56 14.23 / 10.41;
         C0.08/R0.08 24.80 / 23.53; C0.08/R0 27.64 / 19.91. U3h soup offline **4.07 / 2.71**; C0.56/R0.56 10.16 / 9.50;
         C0.16/R0.4 15.45 / 11.76; C0.08/R0.08 64.23 / 72.85; C0.08/R0 39.02 / 48.42. Gate unchanged (U3r soup 80 ms
         27.64 / 19.91 vs N2r soup 8.94 / 9.50). U3h soup offline is our best offline model (Tianyu offline Whisper
         2.03 / 2.71: behind on test_open38, tie on conv34).
       U2o done 2026-11-02 (3-seed means, test_open38 / conv34): offline 8.13 / 6.18; C0.56/R0.56 10.98 / 8.14;
         C0.16/R0.4 14.90 / 13.88; C0.08/R0.08 40.65 / 48.87. Synthetic effect, our pool (U2o vs U2r): ties offline
         (+0.27 / -1.21), better at C0.56/R0.56 on test_open38 (-3.8), tie on conv34 (-1.66). His vs our pool (U2h vs U2o,
         descriptive): his better offline (6.23 / 3.62 vs 8.13 / 6.18). U2o soup (soup4 21661560, test30 / oov50 /
         test_open38 / conv34): offline 0.59 / 0.44 / 6.91 / 6.33; C0.56/R0.56 0.59 / 0.88 / 10.16 / 9.05; C0.16/R0.4
         1.18 / 2.19 / 13.01 / 14.03; C0.08/R0.08 8.88 / 12.72 / 39.02 / 52.04; C0.08/R0 5.33 / 7.46 / 36.59 / 39.82.
         Soup vs its seed mean: better on test_open38, worse on conv34 (offline -1.2 / +0.15, C0.56 -0.8 / +0.9); best-per-lag table unchanged.
       Best per latency vs Tianyu (descriptive, one soup each): 80 ms N2r soup cache70_1 8.94 / 9.50 vs his 8.13 / 9.05
         (behind 0.81 / 0.45); 1.04 s N2h soup cache70_13 5.69 / 6.33 vs his 5.69 / 8.14 (tie / ahead);
         offline U3h soup 4.07 / 2.71.
       560 ms lag (cache70_6, 480 ms look-ahead; job cache706 21667115, asr_aug/unified/cache706.sbatch), test30 / oov50 /
         test_open38 / conv34: N2r soup 0.59 / 1.75 / 7.32 / 6.33 (seed mean 0.59 / 1.75 / 8.67 / 6.63);
         N2h soup 0.59 / 2.19 / 8.94 / 8.14 (seed mean 0.59 / 2.92 / 7.86 / 8.90). Unified at 560 ms (C0.16/R0.4)
         U3h soup 15.45 / 11.76 on test_open38 / conv34. No Tianyu number at this lag.
       Reads: synthetic effect = U2h vs U2r and U2o vs U2r (same rule as above); his vs our pool = U2h vs U2o, descriptive
       (pool size, text domain and epochs all differ). Base comparison with his data = U2h vs N2h; N2h is also our
       in-pipeline rerun of his phone recipe (no soup, our schedule), so N2h vs his 8.13 checks the pipeline.
     - **Step 5 pre-registration (2026-11-03, user: "continue"; no Step 5 result read).** Target: the 160 ms gap
       (N2r soup cache70_1 8.94 / 9.50, oov50 2.63 vs Tianyu 8.13 / 9.05 / 1.32). Two decode-only arms, nemotron_en only.
       S6: one uniform soup of all 6 nemotron_en seeds (N2r 1-3 + N2h 1-3, same base). Scored offline, cache70_1,
         cache70_6, cache70_13. Read, descriptive (one model): S6 vs the N2r and N2h soups per lag.
       PB: NeMo GPU phrase boosting (rnnt_decoding.greedy.boosting_tree, decode-time only) at cache70_1 on the N2r soup
         and N2r seeds 1-3. Phrase lists (asr_aug/unified/make_boost_lists.py), reported apart:
           clean (the claim): the unique sentences of our real train set (s2ov_train + s2_train, 429 clips), i.e. text
             the model already trains on; no eval text.
           words (ceiling): clean + the eval-set words absent from the train vocabulary ("a caregiver supplies the
             vocabulary"); test words are known, so never the claim, and never compared with Tianyu.
         alpha in {0.5, 1, 2, 4}, picked per list by lowest pooled val25 + val30 WER on the N2r soup; other alphas
         descriptive. Primary: clean PB minus no-boost at the picked alpha, on test_open38, oov50, conv34. "Helps" = all
         3 seeds lower than their own no-boost WER and seed-mean gap >= 1 pt on that set, with test30 not worse by
         more than 0.5 pt. Item 1's closed biasing failed by repetition loops in Whisper's autoregressive decoder; PB
         works inside RNNT greedy decoding (one label per frame), so loops are not expected; count hyps with a word
         repeated 3+ times in a row anyway.
       **Step 5 result (2026-11-04, jobs 21718019 / 21718022), test30 / oov50 / test_open38 / conv34:**
         S6 (6-seed soup) offline 0.59 / 0.88 / 5.69 / 4.98; cache70_1 (160 ms) 0.59 / 1.75 / 7.72 / 5.88;
           cache70_6 (560 ms) 0.59 / 1.32 / 9.35 / 4.52; cache70_13 (1.12 s) 0.59 / 0.88 / 5.69 / 4.98.
           vs N2r soup at 160 ms (0.59 / 2.63 / 8.94 / 9.50): better on oov50, test_open38, conv34. vs Tianyu 160 ms
           (1.78 / 1.32 / 8.13 / 9.05): ahead on test30, test_open38 (-0.41), conv34 (-3.17); behind on oov50 (+0.43,
           about 1 word). vs Tianyu 1.04 s (5.69 / 8.14): tie / -3.16. Descriptive, one model, no test-set tuning.
           560 ms test_open38 (9.35) worse than 160 ms (7.72) on the same model: 38-clip noise, so lag is not tuned on it.
         PB: null. Val picks alpha 0.5 for both lists, and even that is worse on val than no boost (soup 7.10 vs 6.80).
           Clean alpha 0.5 minus no-boost (seeds 1/2/3): test_open38 -0.41 / 0 / 0, oov50 +0.88 / +0.44 / 0,
           conv34 0 / 0 / +0.91, test30 +0.60 / 0 / +1.78. Fails "helps" on every set. Ceiling (words, alpha 0.5):
           test_open38 -1.22 / -0.82 / -0.41 (all lower, mean -0.82 < 1 pt), others flat or worse: fails too.
           alpha >= 1 wrecks every set (test30 7.7-36). No repetition loops (0 hyps with a word 3x in a row): the
           failure is boosted phrases replacing correct words, mostly on the closed-set test30.
       Best per lag after Step 5: 160 ms and 1.12 s = S6; 560 ms = S6 on conv34 / N2r soup on test_open38;
         offline = U3h soup. PB closed.
     - **Step 6 = N3 pre-registration (2026-11-04, user: "continue"; no N3 result read).** Question: does Tianyu's
       exact phone recipe, run in-pipeline, reproduce his 160 ms numbers, and do its seeds add to the S6 soup?
       His recipe (package recipe/train_and_average_commands.txt), run with his own code (code commit 0ded70e,
       unpacked to /scratch/pa2753/n3, vendor nemotron_finetune d114687), unchanged except paths:
         experiment sc_o189 (train = s2ov_train 189 real, val = s2ov_val 25), + his 5,378 Higgs rows (taken from the
         package train.csv, since his ovfilt manifests are unreadable to us), batch 2 x accum 2, lr 1e-5 cosine,
         200 warmup, wd 1e-3, 11 epochs, att-context probs 0.25 x 4, lowercase SPM targets, no speed perturb, no
         frozen BN, seeds 7 / 1 / 42, nemo_asr env (NeMo 2.7.3, his version). All 3 seeds on one GPU at once (HPC
         cancels low-util jobs; batch 2 alone ran at 46% on unified). Then a uniform soup = N3 soup.
       Score: tianyu_eval.py, offline + cache70_1 / 70_6 / 70_13, soup and seeds.
       Reads (descriptive, one soup each):
         (a) pipeline check: N3 soup cache70_1 vs his 1.78 / 1.32 / 8.13 / 9.05. Within ~2 words per set = reproduced.
         (b) recipe effect: N3 soup vs N2h soup (same synthetic rows; N2h adds s2_train, val 55, our recipe).
         (c) S9 = uniform soup of N2r 1-3 + N2h 1-3 + N3 1-3, vs S6, per lag. Caveat: N3 trains lowercase targets,
           N2 cased; the scorer lowercases, but mixing targets in one soup may hurt, which (c) shows.
       **Step 6 result (2026-11-04, jobs n3 21879369 / n3_score 21882627), test30 / oov50 / test_open38 / conv34:**
         n3 was preempted 4 times; all 3 seeds resumed from last.ckpt and reached max_epochs=11 (15,312 steps).
         N3 soup offline 2.37 / 0.88 / 6.50 / 8.60; cache70_1 (160 ms) 1.78 / 1.32 / 8.54 / 7.24; cache70_6 (560 ms)
           1.78 / 0.88 / 8.54 / 8.60; cache70_13 = offline. Seeds at 160 ms: test_open38 7.32 / 8.94 / 8.94,
           conv34 7.24 / 7.24 / 9.95 (seeds 1 / 42 / 7).
         S9 offline 1.18 / 1.32 / 8.94 / 9.05; 160 ms 0.59 / 1.75 / 6.91 / 6.33; 560 ms 0.59 / 0.44 / 7.32 / 4.52;
           cache70_13 = offline.
         (a) Reproduced. N3 soup 160 ms vs his 1.78 / 1.32 / 8.13 / 9.05: test30 and oov50 equal, test_open38 +1 word,
           conv34 4 words better (outside ~2 words, but in our favour). Our pipeline does not lose his result.
         (b) Recipe effect, N3 soup vs N2h soup: at 160 ms N3 is better on oov50 / test_open38 / conv34
           (-0.87 / -1.62 / -2.71) and 2 words worse on test30 (N3 has no s2_train). Offline N3 is worse on all four
           (+1.78 / 0 / +0.81 / +2.27). Val25 agrees at 160 ms (9.62 vs 12.82). His recipe suits low lag better; ours
           suits offline.
         (c) S9 does not beat S6. Val25 (picks the model, not test): S9 worse at every lag (offline 9.62 vs 8.33,
           160 ms 13.46 vs 8.33, 560 ms 8.97 vs 6.41, 1.12 s 9.62 vs 8.33). On test, mixed: 560 ms better (oov50 -0.88,
           test_open38 -2.03, conv34 tie); offline and 1.12 s much worse (test_open38 +3.25, conv34 +4.07), worse than
           every component soup. That fits the cased / lowercase target-mixing caveat. S9 closed.
         Tianyu's built-in eval (his code, raw text, no normalization) gives s2ov_test 11.0-12.7 per seed; it is not
           comparable to tianyu_eval.py (normalized), which scored every number in this plan.
       Best per lag after Step 6 (picked by val25): unchanged. 160 ms / 560 ms / 1.12 s = S6; offline = U3h soup.
1. **DONE 2026-10-28, null (3.6).** **Contextual biasing / LM fusion for unseen words (decode-only, ~4 GPU-h).** The page says errors are
   very consistent across Whisper variants (so more ensembling has a ceiling) and lists "personalised phrase completion" as
   future work. Not in Tianyu's ablations. Apply to Tianyu-style best checkpoints we reproduce (encoder-only + old data):
   (a) shallow fusion with an n-gram LM over the patient's sentence material plus the 10k corpus, (b) Whisper prompt /
   keyword biasing with a caregiver word list, (c) N-best rescoring with a small LLM. OOV is the target; test30 must not
   get worse. Bar: semg1 OOV < 10.0, semg2 OOV < 2.1. 5 seeds of the base model, paired bootstrap.
2. **CLOSED 2026-11-11, pre-registered FAIL (borderline), see 4.3 and `asr_aug/synvid/v3/results.md`.** Audio-driven lip sync (LatentSync/KeySync/fine-tuned) unreadable (judge 0.84-1.00); splicing 0.87; real-video oracle V0 passes (W errors 25 -> 18); TTS audio does nothing (24); trained text-to-mouth generator reads well (0.14-0.19) but fails sharpness/likeness, and in training gives 25 -> 22, CI [-7, 0] (a1.0 descriptive 27 -> 20). Ceiling ~4-5 of 81 in-home errors. ~10 GPU-h total.
   Original item: **Audio-conditioned synthetic video for semg3 (~1-2 GPU-days).** Page: synthetic video "so far not successful as they
   need audio as conditions, which semg3 doesn't have". We have Higgs TTS: synthesize audio for new sentences (generic or
   semg1/semg2-adapted voice, or a voice matched to semg3's mouth timing), drive a lip-sync generator on semg3 face crops,
   add the clips to USR 2.0 training. Bar: semg3 OOV50 < 4.24. Gate first: generated mouth crops must be readable by the
   current semg3 lip model (its WER on synthetic clips < 30%) before any training.
3. **DONE 2026-10-28, primary passes (3.6).** **Stack the separately-winning semg1 ingredients, 5 seeds (~1 GPU-day).** encoder-only + old data + both patients +
   fine-tuned Higgs synthetic (13.0 single run) + weight averaging (12.4) + vote (10.3). It is not clear from the page whether
   the 10.0 headline already stacks all of them; the run confirms or improves it, with an interval. Prerequisite for item 1
   (we need that checkpoint family locally).
4. **TORGO at paper scale (old T2, ~1.5 GPU-days), lower priority.** Tianyu's TORGO is a single-run replication; our
   per-speaker Higgs adapters plus 5-15 h LibriSpeech text, 5 seeds. Note: Tianyu found TORGO doesn't help the patients,
   so this is only a TORGO benchmark result.

**New order (user 2026-10-29): after item 0 finishes, do items 5-8 next, then 2 and 4.**

5. **Synthetic-data study beyond Higgs: literature review, then benchmark.** First a literature review of TTS models
   that can be fine-tuned on a few minutes of dysarthric speech (voice-cloning / LoRA / adapter-capable; open weights).
   Then benchmark the top 2-3 against Higgs on the same pipeline (same filter, same Whisper E2 recipe, seeds 1-5). The
   factors to vary, one at a time:
   - TTS model: Higgs vs the shortlisted alternatives.
   - Fine-tuning strategy: zero-shot cloning, LoRA, full fine-tune, per-patient vs pooled adapter.
   - Generation material: what text we prompt with (patient 50-word set, open-vocab / caregiver phrases, LibriSpeech-
     style generic, conversational turns) and how much (dose curve).
   - Synthetic quality: intelligibility (ASR judge), speaker similarity, dysarthric-severity match. Check whether
     quality predicts the ASR gain.
   - Hard rule: no generated sentence may appear in any val, test, oov or s2ov/s3ov eval set, checked by exact and
     normalised string match before training.
   Gate: do the review and shortlist first; a benchmark run needs a model that passes the Higgs filter at a similar
   keep rate.
   - **Review done 2026-10-29: `docs/investigations/tts_synthetic_lit_review_2026-10-29.md`.**
     - Main finding: off-the-shelf zero-shot TTS (F5, Higgs) regresses dysarthric speech toward healthy, intelligible
       speech. The one published Higgs study (Singh et al., Interspeech 2026, TORGO) also finds that hybrid data does
       not beat real-only on average, which matches our null. The methods that help model rhythm and pathology
       explicitly (DARS, IndexTTS + pathology-prefix LoRA).
     - Shortlist: IndexTTS-2 + pathology LoRA, F5-TTS fine-tuned, VoxCPM2 LoRA, with Higgs as the reference.
     - Cheapest first: (step 0) check whether our filtered Higgs clips are easier than real clips for the ASR judge;
       then add an RIR post-processing arm on the existing Higgs clips. Neither needs a new generator.
   - **Step 0 done 2026-10-29 (`asr_aug/stack/diag_synth.py`, job 21326631; report at
     /scratch/pa2753/stack/data/diag_report.md).** Zero-shot whisper-large-v3 WER as a neutral judge, plus rate, pause
     fraction and WavLM-sv similarity to the real-train centroid. Kept pool-A vs real train:

     | patient | zs_wer mean | zs_wer capped at 1 | frac clips < 0.5 | sec/word | spk_sim |
     |---|---|---|---|---|---|
     | s1 real train / synth A kept | 1.059 / 0.933 | 0.909 / 0.924 | 0.04 / 0.02 | 0.865 / 0.870 | 0.921 (LOO) / 0.890 |
     | s2 real train / synth A kept | 0.302 / 0.462 | 0.269 / 0.418 | 0.73 / 0.57 | 0.883 / 0.834 | 0.951 (LOO) / 0.954 |

     - Pre-registered rule: s1 formally "easier" (gap +12.6 pp); s2 not (synthetic 16 pp *harder*).
     - The s1 gap is an artefact: Whisper is at the floor on s1 (median WER 1.0 in every group), and the gap comes
       entirely from hallucinated insertions on the real clips. Capped at 1, synthetic and real are equal (0.924 vs
       0.909).
     - **Reading: the cleanup failure (lit review 1.1) does not explain our Higgs null.** Kept clips are as hard as
       real (s1) or harder (s2), and speaking rate and speaker similarity are close to real. The s2 extra difficulty is
       more likely TTS artefacts than pathology. The only clear acoustic gap is pause/silence fraction (synthetic about 2x,
       0.011-0.016 vs 0.006-0.007), which fits the RIR/channel-mismatch idea.
     - Selecting for "harder" synthetic clips is therefore not supported. Next cheapest step stays the RIR + room-noise
       arm on the existing clips. 12 clips under 1 s were zero-padded for spk_sim; all are in rejected groups.
   - **RIR arm E2R pre-registered 2026-10-29 (user go-ahead), before any RIR clip existed:** design and rule in
     `asr_aug/stack/README.md` ("E2R"). E2 with the same draw and recipe, synthetic clips room-simulated (simulated RIR +
     the patients' own noise floor at real-matched SNR). Primary E2R - E2 on s1_oov, 5 seeds, helps = CI upper < 0.
   - **E2R result 2026-10-29: null** (`asr_aug/stack/results/report_rir.out`; seeds 1-5, val-selected checkpoint).
     Primary E2R - E2 on s1_oov: **+0.81 pp [-3.30, +5.27], p 0.72**, so the rule (CI upper < 0) is not met. WER % E2 vs E2R
     (single-seed mean): s1_test 7.57 vs 6.27 (-1.30 [-4.07, +1.00]), s1_oov 15.16 vs 15.96, s2_oov 2.63 vs 2.46,
     s2_test 0.59 both. Soup: s1_oov 8.07 vs 8.52, s2_oov 1.75 vs 1.32. Last epoch agrees (s1_oov +0.72 [-2.31, +3.69]).
     Room/channel mismatch is not what limits the Higgs clips either. Together with step 0, the cheap no-new-generator
     fixes are exhausted. The remaining item-5 route is a different generator (shortlist: IndexTTS-2 + pathology LoRA,
     F5-TTS fine-tuned, VoxCPM2 LoRA).
   - **Generator benchmark drafted 2026-10-30: `asr_aug/gen/README.md`** (not started; needs the user's go and an OK
     on the bilibili licence). G1 = IndexTTS-2 + per-patient speaker LoRA; G2 = ProtoDisent (IndexTTS-1.5 +
     pathology prefix + GRL), trained pooled with the TORGO controls (not on the cluster yet). Gate on keep rate and
     closeness to real (step 0 metrics) vs Higgs, then E2Gx - E2 on s1_oov, 5 seeds, Bonferroni over generators.
   - **G1 gate 2026-11-01: FAIL on s1 and s2, so no Step B for G1** (`results/gen_gate/g1_gate_report.md`). G1 is
     only closer to real than Higgs on spk_sim. Its speech is about 55% too slow: 1.35 sec/word against 0.87 real
     (s1) and 0.88 (s2), where Higgs is 0.92 / 0.89. Most rejections are duration rejections. Keep rate is 0.23 vs
     Higgs 0.38 on s1, and 0.36 vs 0.88 on s2.
   - **G1d (G1 + s2mel duration control, README amendment 2) 2026-11-02: FAIL on s1 and s2**
     (`results/gen_gate/g1d_gate_report.md`).
     - The rate is fixed: 0.81 / 0.85 sec/word, and keep rate is at least 0.5x Higgs for every voice.
     - The 2x compression costs s1 its voice match (spk_sim 0.76, against Higgs 0.89) and s2 its intelligibility
       (zs_wer 0.68, against real 0.27).
     - The G1 line is closed. G2 (ProtoDisent) was run next (README amendment 3).
   - **G2 (ProtoDisent, README amendment 3) 2026-11-03: FAIL on s1 and s2** (`results/gen_gate/g2_gate_report.md`).
     - Best keep rates of any generator (s1 0.70 vs Higgs 0.38), but closer to real than Higgs on only one metric
       per patient: s1 on rate, s2 on zs_wer.
     - s1 is far too intelligible (zs_wer 0.52 vs real 0.91), the voice match is weak (spk_sim 0.68 s1, 0.82 s2,
       against Higgs 0.89 / 0.95), and clips have many more pauses than real speech.
     - **Item 5's generator benchmark ends here, as pre-registered: no generator passed the gate, so no Step B (no
       E2Gx ASR arms).** Higgs stays the synthetic generator.
   - **G3 (VoxCPM2 + per-voice LoRA, README amendment 4, reopened by the user's "Yes, gate VoxCPM2") 2026-11-04: FAIL
     on s1 and s2** (`results/gen_gate/g3_gate_report.md`).
     - Closer to real than Higgs on no metric. Speech is near-perfectly intelligible (zs_wer 0.02 vs real 0.91 / 0.27)
       and too fast (0.50 sec/word vs about 0.87), with a weak voice match (spk_sim 0.63).
     - Keep rate 0.12-0.16, almost all rejected by the duration filter.
     - **Per amendment 4 the generator benchmark is now closed with no further reopening.** F5-TTS stays unrun.
6. **Diffusion- and GAN-based audio generation (user idea 2026-09-28).** Look beyond Higgs's LLM-style (discrete-token)
   generation: diffusion or flow-matching TTS and GAN vocoders, or voice conversion of healthy speech into the patient's
   voice. Either use one as a generator in item 5's benchmark, or bring a useful technique into Higgs (e.g. a
   diffusion/flow decoder or a better vocoder). Covered by the same literature review as item 5.
7. **Conversation-style data (user idea 2026-10-09, followed up 2026-10-13).** Adapt the collection approach of the
   artificial-conversations ASR paper (to be discussed with Adeen). Collect real conversation recordings to test how the
   models do on actual dialogue, which none of our current test sets cover. Tianyu's related idea: TV-show dialogues and
   conversation history as a decoding prior. Conversational text is also a candidate generation material for item 5.
8. **Test-time adaptation (arXiv 2610.23117, Wang et al., NCMMSC 2026).** That paper builds a sentence-level dysarthric
   AVSR corpus from CDSD videos. It then applies unsupervised test-time adaptation with SGEM (sequence-level generalised
   entropy minimisation) and reports significant CER gains on unseen dysarthric speakers. For us: try SGEM on our
   fine-tuned Whisper / Nemotron for a new session or a new patient (semg1 new data, s2ov). It is decode-time only,
   no labels needed.
   - **Pre-registered 2026-11-03 (user pick "Item 8: SGEM TTA"), before any TTA decode: `asr_aug/tta/README.md`.**
     Episodic SGEM (beam-5 pseudo-label, Renyi entropy + negative sampling, 10 steps) on the stack Whisper E1/E2
     single seeds; scope (encoder LayerNorms or conv stem) and step count picked on val. Primaries (Holm over 2):
     E2 on s1_oov; E1 on semg2 test+oov (unseen patient). Nemotron would be a later amendment.
   - **Result 2026-11-04: null** (`results/tta/report_tta.out`). Every TTA cell is worse than no TTA on val; the
     selected cell (LayerNorm, 1 step) gives E2 s1_oov +0.00 pp and E1 semg2 -0.15 pp, both Holm 1.0. Seed-paired
     CIs put any effect under about 1 pp. TTA changes only 1-2% of hypotheses at the selected cell. The test-oracle
     best step (the paper's reporting) gains at most 1.3 pp. Wang et al.'s gains came from models at 50-140% CER.

### 3.4 Closed (ours)
H2 target-vocab synthetic (null); semg2 per-patient vs pooled (floor); earlier list in 1.2.
Contextual biasing as pre-registered (prompt / token 4-gram fusion / Qwen2.5-1.5B rescoring, no loop guards): null,
repetition loops (3.6). NeMo GPU phrase boosting on nemotron_en at 160 ms (item 0 Step 5): null, no loops; boosted
phrases replace correct words. Stack E2 vs E1: done, helps OOV (3.6).

### 3.5 Shared-split eval set up (2026-10-26)
Splits are Tianyu's own tree (th3482 = Tianyu He): our s1/s2 labels are `LATEST_combined/roles/s{1,2}_*` (now combined_v6), so the rows are already shared.
Built `asr_aug/shared_eval/score_shared.py` (refs from the role file; aborts on row mismatch); validated: N s1_test 6.98 = report 7.0. Our table in `asr_aug/shared_eval/README.md`.
Side results: multi-patient (section 2) runs finished. semg2 is near the floor (large-v3 FT s2_test 0.6-1.2%, oov 5.7-6.0%); pooled s1+s2 no different on s2; the prompt choice doesn't matter on s2.
Large-v3 zero-shot s1_test 85% vs Tianyu's medium zero-shot 0.631 on "Patient", so Tianyu's patient set probably is not s1_test.

### 3.6 Results: item 3 (stack, 5 seeds) and item 1 (contextual biasing), 2026-10-28
Design and amendment: `asr_aug/stack/README.md`. Full outputs: `asr_aug/stack/results/report_{stack,bias}.out`.
Large-v3 encoder-only, seeds 1-5. E1 = old split_v1 + s1_train. E2 = E1 + s2_train + 397 Higgs clips (semg1 old-adapter 138, Oct 1 adapter 139, semg2 adapter 120).

**Item 3: stacking helps semg1 OOV (primary passes).** Val-selected checkpoint, WER % test / OOV:
| system | s1 (semg1) | s2 (semg2) |
|---|---|---|
| E1 single (mean ± sd) | 5.09 ± 2.24 / 21.17 ± 2.14 | 11.60 / 18.33 (not trained on s2) |
| E2 single | 7.57 ± 1.35 / 15.16 ± 2.23 | 0.59 / 2.63 |
| E2 soup (5-seed weight average) | 7.10 / **8.07** | 0.59 / **1.75** |
| E2 MBR vote | 7.10 / 9.87 | 0.59 / 1.75 |
| Tianyu best | 4.1 / 10.0 | 0.6 / 2.7 (Nemotron 3.0 / 2.1) |
- Primary E2 - E1, s1_oov, single seeds: **-6.01 pp [-11.62, -0.98], p 0.020**. Last epoch agrees: -6.46 [-11.24, -2.07].
- s1_test: E2 - E1 +2.49 [-0.81, +6.86], so no test gain (test is near its floor, 30 sentences).
- Soup beats single seeds on s1_oov in both arms: E2 -7.09 [-11.43, -3.08], E1 -5.02 [-10.28, -0.60]. MBR also helps on E2 (-5.29) but less than the soup.
- E2 soup beats Tianyu's bar on semg1 OOV (8.07 vs 10.0) and semg2 OOV (1.75 vs 2.1/2.7). It is still behind on semg1 test (7.10 vs 4.1). Descriptive only: one soup model, 49 OOV sentences; Tianyu's numbers are single runs.
- E2 changes two things (semg2 real + synthetic), so the gain cannot be split between them.
- Synthetic filter caveat: the s1 judge kept only 31%/45% of the new semg1 clips and probably favours easy sentences.

**Item 1: no biasing method helps (all primaries fail).** Clean method - beam, s1_oov, single seeds, Holm over 3:
| arm | prompt | n-gram fusion | LLM rescoring |
|---|---|---|---|
| E1 | +35.96 [+0.45, +106.95], Holm 0.11 | +2.51 [-1.35, +6.55], 0.37 | +0.36 [-2.97, +3.55], 0.83 |
| E2 | +11.57 [-3.41, +68.79], 0.96 | +25.29 [-0.42, +102.91], 0.21 | +11.48 [-3.98, +67.31], 0.96 |
- On the best system (E2 soup) every method is no better than plain beam on s1_oov (beam 8.07; prompt 9.42, LLM 8.52 / words 8.07). The words condition (OOV words given) does not help either.
- The main failure is repetition loops, which push WER past 100%:
  - Prompt biasing with the full word list (words condition) loops often: 17 loops on E1 s1_oov over 5 seeds.
  - n-gram fusion loops grow with lam (E1 s1_oov 0/0/6/15 loops at lam 0.1/0.2/0.3/0.5). On E2 it loops even at lam 0.1 (E2 s2_oov: 8 loops, mean WER 89.9 vs beam 2.7). E2_seed5's val picked lam 0.3.
  - LLM rescoring is near-neutral at mu <= 0.025. Higher mu picks looped 10-best candidates (E2 s2_oov 2.7 at mu 0.025, 52 at mu 0.1). The mean token log-prob rewards repetition.
- Amendment 1 (finer mu grid) changed LLM from clearly harmful to neutral; it did not make it help.
- Possible follow-up (not pre-registered): loop guards (no-repeat n-gram, EOS-aware fusion, a length or repetition penalty on the LLM score). The gain available is small: E2 soup beam is already 8.07 on s1_oov.

### H2 results (2026-10-28; 20/20 jobs done, `asr_aug/report_h2.py`, seeds 1-5, oov rows of the held-out fold only)
Val-selected ckpt oov WER %: N 31.0, NF 25.1, NS 26.5, ON 27.4, ONF 26.4, ONS 21.4.
Primary (Holm over 2): NF-N -5.9pp [-12.7,+0.9] Holm p=0.17; ONF-ON -1.1pp [-7.0,+5.2] Holm p=0.72. Neither "helps" (CI upper not < 0).
Secondary: NF-NS -1.4 (ns); ONF-ONS +4.9 [-0.6,+11.1] (targeted text not better than generic; trends worse). Last ckpt: NF-N -0.2, ONF-ON +0.5, ONF-ONS +4.8.
Verdict: oov-sentence text from the other fold does not help beyond noise; generic synthetic (ONS) is the best arm.

## 4. semg3 synthetic video: audit, literature review and plan (2026-11-10; responds to "how can synthetic video improve semg3 WER")

**Status 2026-11-11:** V0 PASS (A1 - A0 = -7 [-15, -1] W errors, `v0/results.md`); V1 r = 0.14, generator justified
(`v1/results.md`); V2 G4 FAIL: readability passes (a 0.142, b 0.190, d 0.142 vs real 0.231) but sharpness 0.50-0.52 < 0.7
and likeness speed ~1.6 < real p10 1.84; stop rule not fired (`t2m2/g4_report.md`, README A14-A16). V3 run despite the G4 fail (A17, deviation): FAIL, W errors A0 25 / A1 18 / A2 24 /
A3 22, A3 - A0 = -3 [-7, 0], recovery 0.43 < 0.5 (descriptive a1.0: -7 [-14, -1], 0.70; `v3/results.md`). A17 rule on
fail = close the track; 3.3 item 2 not yet rewritten, V4 not run. The text below is the plan as written on 2026-11-10, before any run. It supersedes the order of work in 3.3 item 2 only; the frozen rules in
`asr_aug/synvid/README.md` (A1-A13) stay as they are, and every gate threshold below is either already frozen there
or stricter.
A18 (dose + replication, seeds 4-6): CLOSE per frozen rule. A0 23 / A1 18 / A3x1 18 / A3x5 18; A3x5 - A0 -5 [-12, 0];
dose 0 [-3, 3]; real-video oracle also -5 [-12, 0]. Pooled seeds 1-6: generated video ~2/3 of real gain, test too small
to confirm; ceiling ~4-5 of 81 in-home errors. Synthetic-video track closed (`asr_aug/synvid/a18/results.md`).
In-home error breakdown (0 GPU, `asr_aug/synvid/errbreak/results.md`): 81 chain errors = 10 spoken-form / 12 final / 11
unseen (none with video) / 24 seen sub / 24 del-ins; 39-48 in the 20-best; Tianyu's rh4sp fixes all 8 percent clips.
rh4sp soup through the deployed chain (0 GPU): 84 vs 81 (+3 [-20, 27]); percent 8/8 but 18 clips fixed / 18 broken;
15 other Tianyu chain variants 75-86, none clearly better.
"percent" post-rule on chain (0 GPU, in-sample): R1 primary 80 (-1 [-3, 0]); R2 descriptive 74 (-7 [-13, -3], 7 fixed / 0 broken);
fires 0 on 5 non-home sets (weak check). Needs new home data to confirm (`asr_aug/synvid/errbreak/results.md`).
Tianyu personal-LM re-ranker (plm2, nested CV): rh4sp s1 app45 70 vs App 84 (-14 [-36, 7]); soup 83 (-1 [-25, 23]); none
clearly better, seed noise ~ effect. Re-ranker lever parked until new home data.

A19 (offline-set check of the A18 arms on OOV50, s3ov_test, s3_test; no decision, track stays closed): pre-registered in
`asr_aug/synvid/README.md`; 133/133 eval clips have a unique raw video. Submitted 2026-11-11: devcrop job 22747167 (resubmitted on cpu_short,cs; 22746993 sat pending), then 12 jobs
(A0, A1 decode; A3x1, A3x5 retrained because their checkpoints were deleted after A18), ids in `/scratch/pa2753/synvid/a19/jobs.txt`.
**A19 result (scored 2026-11-11, `a19/results.md`): no detectable change on any offline set.** Reproduction check passes (v0_T W
errors A0 23 / A1 18 / A3x1 19 / A3x5 19). WiSE 0.75, errors summed over seeds 4-6, A0 / A1 / A3x1 / A3x5: OOV50 23 / 23 / 30 / 28
(A3x1 - A0 +7 [0, 16], A3x5 - A0 +5 [-4, 17]); s3ov_test 75 / 68 / 76 / 80 (+1 [-12, 16], +5 [-8, 21]; real video A1 - A0 -7 [-21, 6]);
s3_test 3 / 3 / 3 / 4. Generated clips never below A0 on an offline set.
**A20 result (scored 2026-11-11, `a20/results.md`): no detectable change; point estimate is worse.** 285 generated clips of random
DailyDialog sentences added to 570 unique real clips, seeds 1-5. In-home errors summed over seeds: R 605, RS 634, RS - R +29
[-16, 74] (per model 121.0 vs 126.8; reproduction check ok, R within 15 of 112). Offline: OOV50 +4 [-6, 17], s3ov_test +5 [-8, 17],
s3_test +2 [0, 5]. Chain decode not built (primary showed no gain). Track stays closed.

A20 (generic-text augmentation test, 2026-11-11: does adding generated video of random sentences, known or new words, help on the 193
in-home clips; pre-registered in `asr_aug/synvid/README.md`): R vs R + 285 generated clips, 5 seeds each, model alone, offline
sets secondary; job ids in `/scratch/pa2753/synvid/a20/jobs.txt`; score with `a20/a20_score.py`. Result not yet in. Low power:
per-model seed noise on in-home is about 13 errors.

### 4.1 Audit: where semg3 stands (all numbers from existing reports)
- **Target.** Deployed model = Tianyu's F1 v1.8 (USR 2.0 Huge, visual only, soup of 4 + WiSE 0.75) with the Qwen chain.
  In-home 193 clips / 1,116 words: F1 alone 112 errors (10.04 %), chain 81 (7.26 %). Offline: OOV50 3.51 (8/228),
  s3ov test53 6.65 (23/346), s3_test 0.59 (1/169). Offline sets have almost no room left; the in-home set is the target.
- **What a generator can reach.** Of the 81 chain errors, 24 are on words unseen in the fold's training text. Only 16
  of those are on words with no real video anywhere in the 912-clip pool (`t2m2/step0.md`); the other 8 already have
  real video. Chain error rate on unseen tokens: 6/97 when F1 trained on the word in real video, 16/110 when no video
  exists. If synthetic clips were as good as real ones, expected saving is about 9 errors (81 -> ~72, 7.26 -> ~6.5 %).
  The hard ceiling is 16 errors. The other ~57 errors (seen words, final-word drops such as "percent" 0/8) are not
  reachable by new-word video.
- **Pixel routes tried, all failed the readability gate (judge USR 2.0 Huge, bar 0.372, real clips 0.07-0.27):**
  LatentSync 1.6 zero-shot 0.871; KeySync 0.995 (leak 1.00); LatentSync fine-tuned on 240 clips 0.839 (0.433 on its own
  training sentences); audio-rate arms 0.883 / 0.925; diphone/word splicing 0.909 (50-word inventory) and 0.868
  (584-word inventory), 0.870 on held-out open-vocab sentences. Sharpness 0.64 of real for every diffusion arm.
  The A12 stop rule fired ("recommend closing the synthetic track"); A13 (targeted text-to-mouth) was opened after it.
- **A13 step 0 is finished** (pool 912 clips = 46 min, 882 for generator training, crops 912/912, timings 912/912,
  text pool 48,838 sentences). Step 1 (train the generator) is waiting for a go.
- **Decode-only bars any generator must beat:** F1 105/1116 (phrase bonus, not significant), chain 81/1116 (`pbias/results.md`).
- **Related nulls:** synthetic audio for semg1/semg2 (H, H2, re-voicing), +298 real v3.4 clips gave no in-home gain,
  date-split home data gave no gain; only home data x4 with spoken-form targets moved in-home errors (seed-fragile).
- **Gaps in the existing plans.** (1) No measurement of how much *real* video of a new word helps, so the ceiling
  above is descriptive, not tested. (2) No control for text exposure: a synthetic clip also shows the decoder the
  new word, so a gain could come from text, not pixels. (3) Gate G4 tests readability by a lip reader, which the
  generator's own lip-reader loss optimises; it does not test whether the clips teach the patient's articulation.
  (4) G4 has no set of sentences whose words are absent from generator training, which is the only case that matters.
  (5) `PLAN.md` 3.3 item 2 still shows the original text.

### 4.2 Independent literature review (three searches, 2026-11-10; "sec." = number seen only in a secondary source)
- **Readable generated mouths come from a lip-reading loss, not from sync.** TalkLip (2303.17480, LRS2, AV-HuBERT
  reader): real 23.82 WER, Wav2Lip 82.06, TalkLip 23.43; the same model without the lip-reading loss 103.57. SyncDiff
  (2503.13371): Wav2Lip 90.67, SadTalker 110.64, DiffTalk 114.34, SyncDiff 67.40. No 2024-2026 diffusion lip-sync paper
  (LatentSync, KeySync, MuseTalk, OmniSync, Sonic) reports a lip-reading WER; LatentSync's own paper lists inpainting
  shortcuts and VAE loss of lip detail. Our 0.84-0.99 results match the published pattern.
- **Text-driven generation:** Text2Lip (2508.02362, GRID): reader WER 39.43 full model, 52.64 text only, TTS-driven 44.29
  vs real-audio-driven 39.48. No code. DualLip (2009.05784) is GRID-scale. No person-specific NeRF/Gaussian method
  (SyncTalk++, InsTaG, MimicTalk) reports readability; lip accuracy is the first thing they lose with little video (2511.07940).
- **Synthetic video as VSR training data** (numbers re-checked against the full text on 2026-11-11):
  SynthVSR (2303.17200): 438 h LRS3 36.7 -> 28.4 (27.9 with LM) with 3,652 h synthetic, from-scratch models; 30 h real
  104.0 -> 43.3; synthetic only 100.3. LipGen (2501.04204): +0.2 on LRW from synthetic clips alone (91.8 -> 92.0, Table III;
  92.8 with its other modules vs 89.5 baseline). Buitrago et al. (2609.31961, AV-HuBERT Large, Spanish): video-only
  LIP-RTVE 90.4 real -> 68.0 mixed, synthetic-only 97.4; MuAViC only 102 -> 98; AVSR up to 16.2 % relative. Catalan
  (2603.08249) video-only 105 %, synthetic mouth opening less varied than real. Sato et al. (IVCNZ 2025,
  10.1109/ivcnz67716.2025.11281861, abstract only): Japanese, 13 speakers, Real3D-Portrait; phoneme error rate 0.535 ->
  0.274 when train and test are both in the generated domain; worse on unknown sentences. Gains shrink as the real
  baseline gets stronger. All of these drive the lips from audio; semg3 has none.
- **Other video tasks** (abstracts and text read, most tables not): PHAV 1612.00881 (game-engine action videos + small
  real set help UCF101/HMDB51); fractal pre-training 2411.17584 (near Kinetics pre-training); pseudo-motion from images
  2409.06665 (no audio, no real video; an untried idea); 2410.24213 (synthetic videos close 97.2 % of the UCF101 gap
  to natural-video pre-training); RoCoG-v2 2303.10280 (synthetic-to-real shift dataset, no claimed gain); LLaVA-Video
  2410.02713 (synthetic instruction data, abstract only). Mission Balance 2505.09858 (surgical, text-conditioned
  diffusion for rare classes): gain on two tasks, +7 balanced accuracy on one with rejection sampling and modest without;
  one of three generators gave no gain; table numbers not readable. Lesson: filter generated clips (our judge filter).
- **Not found anywhere:** synthetic video of one specific speaker used for lip reading; any measured gain on unseen
  words; any patient / laryngectomy case; training VSR on synthetic landmarks or features. A positive result here
  would be new, and the prior for it is low.
- **Without pixels:** u-HuBERT (2207.07036) reports that audio-only fine-tuning of a shared audio-visual encoder
  transfers to visual input; USR 2.0 (2602.19316) is such an encoder. Text injection (JOIST 2210.07353, 4-14 % relative on
  rare words, sec.) is untested for lip reading. Personalised lip reading (2409.00986): 47.3 -> 40.9 with prompts + LoRA,
  40.0 full fine-tune, no unseen-word analysis.
- **What it changes:** A13's frozen lip-reader loss is the one ingredient with published support, so A13 is the only
  generator worth one more attempt. The loss also creates the risk in gap (3): TalkLip's clips read *better* than real
  video because the mouths become "more standard", i.e. they carry the reader's prior, not the speaker's.

### 4.3 Plan (ordered; stop and report at each DECISION)
Split used by V0-V3, built once from the 912-clip pool, no eval role touched: pick word types W that occur in 2-6 pool
clips and are outside the s3 50-word set; T = ~100 clips containing W words (test), S = the other pool clips
containing W words (support). Metric: word errors on W tokens in T, model alone, F1 recipe (1,000 updates), seeds 1-3,
paired clip bootstrap. Split seed and W list are frozen before any training. Cost per F1 run is unmeasured (estimate
1-2 GPU-h); V0 measures it.

| step | what it tests | expected effect | cost | pass / fail |
|---|---|---|---|---|
| **V0. Real-video oracle** | Arms A0 = pool - T - S, A1 = pool - T. Does real video of a new word lower errors on that word? Also reproduces F1 training with our own crops. | A1 below A0 on W tokens; size unknown (descriptive 6 % vs 15 %) | 6 runs, ~6-12 GPU-h | Pass: A1 - A0 CI upper < 0. Fail: **close the synthetic-video track**, since a perfect generator cannot beat real video. DECISION |
| **V1. Text-exposure control** | A2 = A0 + the S sentences as Higgs TTS audio through the audio input of the shared encoder (if `usr2_ft.py` exposes it; otherwise report and skip). How much of the oracle gap needs no pixels? | 0-50 % of the gap (u-HuBERT-style transfer; untested for lip reading) | 3 runs, ~3-6 GPU-h + TTS < 1 | No pass/fail; fixes the bar V3 must beat. If A2 recovers >= 80 % of the gap, pixels are not needed: report. DECISION |
| **V2. Generator (A13 step 1 + gate G4)** | Text-to-mouth generator with frozen lip-reader loss, trained on pool - T - S - heldout30. Loss reader = Auto-AVSR LRS3 VSR (different family from the judge). | G4 pass chance low (every earlier route failed; lit supports only this loss) | 8-12 GPU-h + G4 < 1 | G4 as frozen (readability <= 0.372 on held-out 30 and on 100 new sentences, validity >= 0.98, sharpness >= 0.7, likeness in band) **plus new (d):** readability <= 0.372 on the S sentences, whose W words the generator never saw. Stop rule as frozen (held-out > 0.6). Fail: close. DECISION |
| **V3. Does it teach?** | A3 = A0 + generated clips of the S sentences. Fraction of the V0 gap recovered by synthetic instead of real video. | 0-50 % of the gap | 3 runs, ~3-6 GPU-h | Pass: A3 - A0 CI upper < 0, A3 recovers >= 50 % of the A1 - A0 gap, and A3 beats A2. Fail: close. DECISION |
| **V4. In-home training test (A13 step 3, as frozen)** | Retrain generator on all 882 clips; R vs R + S (<= 500 clips, <= 50 % of real, greedy new-word text), 3 seeds, chain decode, 193 in-home clips. | Best case -9 errors (81 -> ~72); likely 0 to -5 | generator 8-12 + 6 runs + chain decode, ~20-30 GPU-h | Pass: pooled in-home word errors R+S - R CI upper < 0 and below 81 with the chain; offline sets not worse. Only on a go. |

- Total if every step runs: about 45-70 GPU-h; the first decision (V0) costs 6-12.
- Closing rule: on any fail, write the outcome into 3.3 item 2 in the style of the other items and stop. The levers
  with support for the remaining ~57 errors are outside this track: more home data with spoken-form targets, and
  confidence-filtered self-training on unlabelled in-home clips (USR 2.0 pseudo-labelling).
- Not planned, with reason: more zero-shot lip-sync models (none reports readability; four failures), NeRF/Gaussian
  person-specific heads (no readability evidence), more splicing (two failures, coarticulation), adding a lip-reading
  loss to LatentSync (VAE decode in the loop, training code unconfirmed).

### 4.4 Open questions before V0
1. The A12 stop rule recommended closing the track. Continue under A13 with V0-V4 recorded as amendment A14?
2. Primary target stays the in-home 193 clips with the chain (A13), not the offline OOV50 4.24 bar?
3. May the synthetic text set include number / percent spoken forms (the "percent" 0/8 case), given that selection
   may not use in-home words?

## 5. semg3 WER: full audit + literature review, with or without synthetic video (2026-11-11; responds to "how can we improve semg3 WER using or without synthetic video")

No run in this section; 0 GPU. Sources: sections 3-4, `asr_aug/synvid/{v0,v1,v3,a18,errbreak,pbias,endclip}/results.md`, and a
read-only pass over Tianyu's `runs/s3v34/{v19_v1,home_eval_v1,newfam_v1}` comparison files (counts only, his scorer: v1.8 = 81).

### 5.1 State
- Offline sets are at the floor (s3_test 0.59, OOV50 3.51 -> 1.75-2.19 on Tianyu's v1.9.1 / route A, s3ov_test 6.65). Target = in-home
  193 clips / 1,116 words: v1.8 chain 81 errors (7.26 %).
- Tianyu v1.9 family on the same 193 clips: V soup4 79; AV soup4 (real weak audio + video) 71 (-8 [-31, +11]); route A 75;
  spoken-form targets (labt) AV 68 (-7 [-22, +5] vs route A); V+AV union re-rank 67 (-14 [-36, +6] vs v1.8). None has a CI below 0.
- **Binding limit = test power.** The same recipe gives 62 / 85 / 82 / 81 errors across 4 seeds (`pl/seedaware_cmp_v1.json`); paired
  CI half-width is about +-15-25 errors. No effect seen so far exceeds 14. Rough scaling: about 4x the clips (~800) to resolve +-10.

### 5.2 Closed, do not retry (new since section 4; Tianyu's files unless marked ours)
FLARE model family (plain +3, n-best worse, fusion +3.75 [-6, 13]); generative error correction with Qwen (+20 to +72 errors);
MWER training (0 / +3); negative mining (-2 to +4); MBR (0); CTC weight 0.3 / 0.5 (+17.5 / 0); context prompt in the model (+8 vs
control); concat aug (+9 to +13); mixing (+12); public video 400 / 1200 clips (+10.5 / +20.5); pseudo-labels on 66 phone clips (0 to
+3); video dropout 0.2 / 0.4 (-4.5 / +17.5, both ns); env aug light / heavy (-2 / +3.5); length penalty (+1); personal LM plmA (0
[-17, 16]); dialogue LM (+1 to +7); VALLR zero-shot (near chance); Omni-AVSR (not run: Llama 3.2 licence).
Ours: synthetic video (A10-A18, ceiling 4-5 of 81, dose flat); TTS audio through the shared encoder (r 0.14); phrase bias on the
chain (0); end padding (+3); rh4sp through the chain (+3 [-20, 27]).

### 5.3 Literature (searches 2026-11-11; adds to 4.2)
- Speaker adaptation keeps paying with more target video: Yeo et al. 2409.00986, 1 -> 45 min, WER falls monotonically (47.3 ->
  41.5 vision-only); Kim et al. 2208.04498, GRID 11.12 -> 5.67 with 5 min. Matches V0 (real video of a word: -28 % errors on it).
- Synthetic video for VSR: nothing new since 4.2. No paper shows synthetic video of one specific speaker improving that speaker's
  lip reading; no patient case; no dysarthric / laryngectomy synthetic-video result at all. 2603.08249 (Wav2Lip, zero-AV-resource)
  is a from-nothing setting, not a strong-baseline one.
- LLM decoders: Jain & Harte 2509.14880 find they improve contextual reasoning, not visual features. Context-aware decoding
  (Liu et al. 2506.02012, Mandarin CNVSRC): CER 45.2 -> 43.2 and 41.9 -> 38.9 with the preceding 30 s transcript, trained in.
  Our chain already uses app context at re-rank; in-model context was null here.
- Hypothesis-level A+V: DualHyp (ACL Findings 2026) composes ASR and VSR n-bests with an LLM under corrupted audio. Here the
  selection-only version is the union re-rank (67); the generative version is screened out by the GER failure.
- Laryngectomy: del Blanco et al. 2606.09667, 3 laryngectomised speakers, lip-only 75.1 vs sEMG+lip 68.2 WER, CIs overlap (via
  an extracted summary, unverified). SRAVI (Fassler et al. 2026) is a phrase-list app returning 3 candidates; numbers not read.
- Learning from user picks: Zhou et al. 2310.00141 (corrections as labels, filtered). Few-shot phrase matching: LipLearner
  (2302.05907), 30 commands, 81.7 % one-shot. Pose: 2606.00751 (pose-conditioned FiLM), Kang et al. 2021 (frontalisation).

### 5.4 Left to run (ordered; all 0 GPU until new data exists)
1. **Capture-covariate error diagnostic** on the 193 clips: errors vs head pose, face size, blur, brightness, frame timing. Tests
   whether the ~33 errors outside the 20-best are capture failures (then the fix is app-side framing, not the model). ~2 h, CPU.
2. **Phrase-recurrence diagnostic**: share of in-home clips whose sentence (or 3+-gram) recurs in other folds. If >= ~15 %, pilot a
   phrase-bank match on encoder embeddings (LipLearner-style) for buckets 4-5 (48 seen-word errors). ~1 h, then a few GPU-h.
   **Done 2026-11-16 (`asr_aug/synvid/errbreak/results.md`): 0 of 193 in-home sentences recur; 10 (5 %) share a 5-gram, 64
   (33 %) only a 3-gram. Below threshold: no phrase-bank pilot.**
3. **Next in-home collection spec** (the only lever with evidence): text list covering the 103 in-home word types with no patient
   video plus number / percent spoken forms; app-side logging of the user's top-5 pick as a label (v1.9 has the exact sentence in
   top-5 for 181 / 193 clips); a held-out block of >= 400 clips never trained on. Needs the user, Tianyu and the patient.
4. **On the new test block, frozen before decoding:** percent rule R2, V+AV union, labt, personal LM. Synthetic video V4 only after
   these, and only if the new block gives the power to see 4-5 errors (~20-30 GPU-h).

### 5.5 Text-to-video generators: what could be tried next (literature check 2026-11-11, 0 GPU)
Full review: `docs/investigations/lit-review-text-to-video-generators-2026-11-11.md` (16 papers; one search lost to a usage limit).
- No drop-in exists. No 2025-2026 foundation / avatar model reports a lip-reading WER on its output; three 2026 benchmarks
  (AVGen-Bench, OmniHuman, T2AV-Compass) score lips with SyncNet-style sync only. Audio WER of generated speech 0.23-0.30.
- Only new candidate: **LTX-2.3** (open weights, gated licence, open LoRA trainer). Kill test first: zero-shot, patient frame +
  sentence in prompt, ~30 clips, existing judge and G4 thresholds, 2-3 GPU-h; stop if readability > 0.6. LoRA on the pool only if it passes.
- Optional G4b: our generator + SSIM / adversarial loss (ParaLip) or a flow-matching head; fixes the G4 sharpness / motion fail,
  expected at most ~1-2 more errors since blurry clips already give ~2/3 of the real-video gain.
- Skip: Ovi (no training code), MOVA (behind LTX-2), closed APIs (patient video would leave the cluster), Text2Lip / OmniTalker
  (no code), STARCaster / MoCoTalk / Lip Forcing / EditYourself (audio-driven, closed by A10-A12).
- Order: wait for A20. No change there = generated video is not the constraint, run none of this. Gain = LTX-2.3 gate, then G4b.
  Not run; needs a go.
- 2026-11-11, Preyansh: "Wait for A20". LTX-2.3 gate and G4b are on hold until A20 is scored (jobs in `/scratch/pa2753/synvid/a20/jobs.txt`).
- 2026-11-11, A20 scored: no detectable change (RS - R +29 [-16, 74] in-home). By the order above, generated video is not the
  constraint: **LTX-2.3 gate and G4b are not run.** Reopen only with a new, larger in-home test block (5.4 items 3-4).

## 6. semg3 synthetic video, round 2: other generators + small-set screen, overall-WER goal (2026-11-12; responds to "start the other synthetic video experiments, LTX 2.5, small sets from other models, goal = WER in general")

**Nothing in this section has been run.** It reopens the track closed by A18 / A20 on Preyansh's request (to be recorded as
amendment A21 in `asr_aug/synvid/README.md` before any job; a deviation from the A20 line "reopen only with a new, larger
in-home test block"). Literature delta: `docs/investigations/lit-review-synvid-generators-2026-11-12.md`.

### 6.1 Numbers this plan starts from (existing reports; cluster looked at 2026-11-12 01:36, read-only)
- Target: in-home 193 clips / 1,116 words. Model alone 112 (F1) / 121.0 per model (A20 arm R, seeds 128 / 126 / 125 / 119 / 107);
  chain 81.
- A20: R + 285 clips of our own generator, random DailyDialog text: **+29 [-16, 74]** summed over 5 seeds. Point estimate on the
  harm side at a 50 % dose.
- Real-video oracle: -5 [-12, 0] on new-word tokens; new-word ceiling 4-5 of 81. 57 of 81 errors are on words already seen.
- Our generator: readable (0.142-0.190, bar 0.372, real 0.231) but sharpness 0.50-0.52 (bar 0.7) and speed 1.6 (real p10 1.84).
- Related harm: real public video 400 / 1,200 clips +10.5 / +20.5 (Tianyu). Classical env aug -2 / +3.5.
- **Test power is the binding limit.** Per-model seed noise ~13 errors; a 5-seed paired contrast has a CI half-width of ~45 summed
  (~9 per model, ~7 %). A small-set screen can only see effects of that size; smaller ones need the confirm stage (6.3 step 7).
- Cost per training run ~0.3 GPU-h (A18: 12 runs + decode ~4 GPU-h). Training is cheap; generation and env builds are the cost.
- Cluster (re-checked 2026-11-12 ~02:00): `/scratch` 4.55 / 5.00 TB (91 %), ~450 GB free; `synvid/` 160 GB (`models` 68 GB,
  `envs` 24 GB). `a20/runs/{R,RS}/seed1-5` hold `best.json` + `train_done.json`; `a20/score.json` reproduces 605 / 634; no
  checkpoint file seen two levels down, so per-clip hypotheses must be located or R re-decoded / retrained (~2 GPU-h).
  Driving audio ready: `drive/final` 2,261 files. Generator `t2m2/gen/gen.pth` present. Queue: 2 pending jobs, not synvid.
  FairShare: pr_39_general 0.192, pr_60_general 0.184 (re-check at submit).
- Literature on dose and recipe (lit note, second pass): AudioVSR finds a synthetic share near 50 % (1:1) best and small
  shares unstable, on weak baselines (28.6 -> 26.0). SoniGAN (silent speech, ultrasound) gains 25.9 -> 23.6 overall WER by
  **pre-training** on 5:1 synthetic and then fine-tuning on real data. A20 mixed 0.5:1 into the final fine-tune.

### 6.2 Already closed, not repeated here
LatentSync 1.6 zero-shot and fine-tuned, KeySync, audio-rate arms, diphone / word splicing (A10-A12); own generator on new
words incl. x5 dose (A17, A18); offline sets (A19); own generator, generic text, 50 % dose (A20); TTS audio through the shared
encoder (V1); public real video, concat aug, mixing, env aug (Tianyu). Skipped for no code: ID-LoRA, PortraitDirector,
IMTalker, Text2Lip, OmniTalker. Skipped as closed APIs: Veo, Kling, Sora, Seedance (patient video would leave the cluster).

### 6.3 Plan (priority order; stop and report at each DECISION)
Common rules, frozen in A21 before step 1: data rules of README section 2 (templates / first frames from s3_train only, no eval
clip feeds any decision, no in-home frame used as a source); leak rule of A18; crops by `crop_pipeline.py`; judge and G4 code
unchanged, thresholds never loosened. **Gate G5** per generator = G4 on 30 clips: validity >= 0.98, readability <= 0.372,
sharpness >= 0.7, likeness in band; kill if readability > 0.6. A generator may enter the training screen on validity +
readability alone (A17 precedent, recorded as a deviation), sharpness and likeness reported.
**Screen text:** one fixed list of 100 sentences, 3-10 words, every word in the R training vocabulary, seeded draw from
`t2m2/text` after the leak rule; the same 100 for every generator. Dose 100 clips = 18 % of the 570 unique real clips.
**Screen readout:** arm R + S_g vs R (A20 arm R, seeds 1-5, reused if its hypotheses reproduce 605; else retrained), in-home
word errors summed over 5 seeds, model alone (WiSE 0.75, beam 10, CTC 0.1), paired clip bootstrap 4,000 draws; offline sets and
teacher-forced reference loss per clip descriptive.

| # | step | what it tests | expected effect on in-home WER | cost | pass / fail |
|---|---|---|---|---|---|
| 0 | **A21 freeze + capture-covariate diagnostic** (5.4 item 1, never run) | Do in-home errors track head pose, face size, blur, brightness? Decides whether step 5 runs. Also checks A20 R hypotheses exist. | none (diagnostic) | 0 GPU, ~2 h CPU | Covariate "matters" if errors/word in the worst tercile >= 1.5x the best tercile with a bootstrap CI excluding 1. |
| 1 | **LTX-2.5 text-to-video gate** | Patient first frame + text prompt with the sentence quoted as spoken dialogue (image+text -> video+audio); 60 generations to keep 30. Label check: whisper on the generated audio must match the sentence exactly (WER 0), else the clip is dropped; yield is reported. 24 -> 25 fps. No driving audio. | none yet; P(readability <= 0.372) ~15 % (no zero-shot pixel route has passed; published audio WER of this model class 0.23-0.30, so expect ~1 in 3 clips dropped) | env + 66 GiB download, 3-5 GPU-h on an 80 GB+ GPU | G5. <= 0.372: to step 3. 0.372-0.6: step 6 decision. > 0.6: LTX zero-shot closed, step 6 only on a go. DECISION |
| 2 | **Screen harness with our own generator (G0)** | R + 100 G0 clips of the screen text. Is a small dose of known-word text different from A20 (50 % dose, random text)? Builds the harness every later arm uses. | 0; noise +-45 summed | generation minutes + 5 runs, ~2 GPU-h | "promising" = RS - R <= -25 summed; "harm" = CI lower > 0; else "no change". |
| 2b | **Synthetic pre-training arm** (SoniGAN recipe; new, not a mixing arm, so the 50 % cap does not apply; recorded in A21) | Stage 1: 1,000 updates on 2,850 G0 clips (5:1, known-word screen-style text, leak rule) + real; stage 2: the unchanged R recipe on real clips only. Does synthetic video help as pre-training when it is kept out of the final fine-tune? | 0 to -25 summed; P(promising) ~10 % (our model is already pretrained on thousands of hours) | generation < 1 GPU-h + 5 two-stage runs, ~4 GPU-h | Same screen rule vs R. Promising: every later generator is also tested this way. |
| 3 | **Small-set screen, other generators + mix** (the small-sets idea) | One arm per generator that passed step 1 / 4, plus a mix arm (100 clips, equal parts per generator incl. G0). Does any source, or source variety, lower errors? | 0 to -25 summed; P(any arm promising) ~20 %, about half of that by chance | 100 clips per generator (LTX ~2-3 GPU-h) + 5 runs per arm (~2 GPU-h) | As step 2. Promising arms go to step 7, at most two. No promising arm: stop, report. DECISION |
| 4 | **Second text-to-video generator: MOVA gate** | MOVA-720p (Apache-2.0, image+text -> video+audio, LoRA scripts in the repo), same 30 sentences, first frames and label check as step 1. Ovi (inference only) as a third small set if MOVA passes; Kandinsky 6.0 only after its licence and weights are verified. | P(pass) ~10 % (lower lip scores than LTX on the shared benchmarks) | env + weights, 3-4 GPU-h | G5. Pass: joins step 3. Fail: closed, no fine-tune. |
| 5 | **Self-reenactment capture augmentation** (only if step 0 says a covariate matters) | LivePortrait: real pool clips re-rendered at the pose / scale the diagnostic names, source frames from pool only. Real articulation, exact labels. 100 clips into the screen. | 0 to -25 summed; the one arm aimed at seen-word errors | < 1 GPU-h generation + 5 runs, ~3 GPU-h | G5 on 30 clips, readability vs the same clips un-rendered (must stay <= 0.372), then screen rule. |
| 6 | **LTX-2.5 text-to-video LoRA on the pool** (only if step 1 gave <= 0.6, or LTX is promising in step 3) | Trainer mode I2V (first-frame condition; video and audio both generated), pool - heldout30, caption = fixed scene line + the transcript as quoted dialogue, LoRA trigger word. Audio target per clip = Higgs TTS of the transcript time-warped to the patient's video-CTC word timings (912 / 912 exist), so the generated audio stays a usable label check; fallback video-only (`data.skip_audio`). Start from the shipped I2V config (rank 32, lr 1e-4, 2,000 steps). Does 46 min of the patient teach LTX the text -> patient-mouth mapping? | Gate first; training gain unknown | 15-30 GPU-h on an 80 GB+ GPU (cap 30), + ~20 GB | G5 on heldout30 + 100 new sentences; must beat the zero-shot readability; then screen. Needs a go. DECISION |
| 6b | **Lip-reader loss on the LoRA** (own code after STARCaster / MoCoTalk; only if step 6 lands in 0.372-0.6) | Custom `TrainingStrategy`: decode a few frames per step, crop the mouth, match frozen Auto-AVSR features. Does the one loss with published support make LTX mouths readable? | readability down; training value unknown | ~2-3 days of code, 10-20 GPU-h | G5 readability <= 0.372 and not below real (0.231) by more than our generator is (reader-prior check). |
| 7 | **Confirm** (only for arms promising in step 3 / 5 / 6) | Fresh seeds 6-15, R and the arm, screen seeds excluded (no winner's curse). | detects ~-6 per model (~5 %) | 20 runs per arm, ~6-8 GPU-h | Commit = CI upper < 0 on seeds 6-15, Holm over the confirmed arms, offline sets not worse. Else close the arm. DECISION |
| 8 | **Commit test in the deployed recipe** (only on a step 7 pass) | Soup of 4 + WiSE 0.75 + Qwen chain, with vs without the synthetic set. | must beat 81 | 8 runs + chain decode, ~6-10 GPU-h | In-home chain errors below 81 with CI upper < 0 vs the matched no-synthetic soup. Needs a go. |
| 9 | **Two-stage generator, own code after Text2Lip + ParaLip** (replaces G4b; only if G0 in step 2 or 2b has a point estimate <= 0 and no external generator passed) | Stage 1 text -> lip-landmark trajectory, trained on the saved FAN landmarks of the pool; stage 2 landmark -> 96x96 crop renderer with SSIM + adversarial loss. Is blur / slow motion why G0 clips do not help? | at most a few errors | ~3-4 days of code, 10-15 GPU-h | G4 in full: sharpness >= 0.7 and speed in band with readability still <= 0.372; then screen. |
| 10 | **LTX-2.5 audio-to-video gate** (audio-driven; after steps 1 and 4 are scored) | Same model and env as step 1, mode `A2VidPipelineTwoStage`: patient first frame + Higgs driving audio from `drive/final` (label = text, whisper <= 0.10 already checked). 30 clips, same sentences as step 1. Is audio a better driver than the prompt for this model? | P(readability <= 0.372) ~15 % | no new download, 1-2 GPU-h | G5. Pass: joins step 3. 0.372-0.6: step 12 decision. > 0.6: closed. |
| 11 | **Wan 2.2 audio-driven gate** (after step 10) | Wan-S2V-14B zero-shot, 30 clips, same driving audio and first frames; TalkVerse-5B instead if S2V weights or licence block. | P(pass) ~10 % (same class as LatentSync / KeySync) | env + ~50 GB, 2-3 GPU-h | G5. Pass: joins step 3. Fail: closed, no fine-tune. |
| 12 | **LTX-2.5 audio-to-video LoRA** (only if step 10 gave <= 0.6 and beats step 1; replaces step 6, never both) | Trainer mode A2V (video generated, audio frozen), shipped config (rank 32, lr 1e-4, 2,000 steps, 25 fps) + first-frame condition; audio per clip = Higgs TTS time-warped to the patient's word timings. | Gate first; training gain unknown | 15-30 GPU-h on an 80 GB+ GPU (cap 30) | G5 on heldout30 + 100 new sentences; must beat step 10; then screen. Needs a go. DECISION |

- Order of submission: steps 0, 1, 2, 2b start together (independent); 4 while 1 runs; 3 when a generator passes; 5-9 are conditional; 10 and 11 after 1 and 4 are scored; 12 conditional.
- **Priority, 2026-11-12, Preyansh:** first "focus on text->video models, audio driven video models aren't that great", then
  "keep audio ones also but first focus on text->video". So text-driven generators go first (steps 1, 2, 2b, 3, 4, 6, 9: LTX-2.5
  prompt mode, our own text-to-mouth generator, MOVA, Ovi) and the audio-driven ones are kept as steps 10-12, run after the
  text-to-video gates are scored, whatever their outcome. Changed before any run. Step 5 (video-driven re-rendering of real
  clips) stays conditional on step 0. Not usable: MiniMax H3 (open weights reported to exclude the US; secondary source).
- Dose: the screen stays at 100 clips (the small-set idea). Because AudioVSR finds small shares unstable, an arm promising at
  100 is confirmed in step 7 at both 100 and 285 clips (the frozen 50 % cap).
- Budget: first decision (steps 0-2b) ~9-11 GPU-h. Steps 0-4 ~16-19 GPU-h and ~120 GB scratch (fits in ~450 GB free). Audio gates
  (10, 11) +3-5 GPU-h and ~50 GB. Everything, if every conditional step fires, ~90-120 GPU-h (steps 6 and 12 are alternatives).
- Expected outcome, stated before any run: most likely no arm reaches "promising"; P(a generator is committed after step 8)
  ~5-10 %. The value of the round is a clean answer on whether a *different* generator changes the A20 result.
- Closing rule: if steps 1, 4, 10, 11 fail G5 and steps 2, 2b, 3, 5 give no promising arm, write the outcome here and close the track for
  good; the remaining levers are 5.4 items 2-4 (phrase recurrence, new in-home collection, frozen tests on a new block).

### 6.4 Open questions (defaults in brackets; I proceed on the defaults unless told otherwise)
1. `Lightricks/LTX-2.5` is gated: you have to accept the licence on Hugging Face with your account; I cannot accept terms for
   you. Academic use is not spelled out on the model card. [You accept; internal research use only, no fine-tune leaves the cluster.]
2. Screen text: known-word sentences [default] or random DailyDialog as in A20?
3. Is Tianyu running any generated-video arm (LTX or other)? [Assume no; I check his page before step 1.]
4. LoRA audio stream (step 6 only): Higgs TTS time-warped to the patient's word timings [default], the patient's weak audio, or
   video-only (`data.skip_audio`)?

### 6.5 Papers without code: write our own? (2026-11-12, Preyansh's question)
Yes where the method is small and trains on our 46 minutes; no where the value is weights trained on thousands of hours.
- **Text2Lip** (text -> visemes -> landmarks -> renderer): yes, step 9.
- **STARCaster / MoCoTalk** (lip-reader loss inside video diffusion): yes, as step 6b on the LTX-2.5 LoRA; the trainer supports
  custom losses.
- **ID-LoRA:** not needed; the trainer already has IC-LoRA, and identity comes from the first frame plus the pool LoRA.
- **PortraitDirector, IMTalker, Stable Video-Driven Portraits, OmniTalker:** no; without the pretrained weights the code is
  an untrained model. LivePortrait covers reenactment.
Both "yes" items are conditional steps, not first steps: they cost days of code and A20 says our own-family generator is not
yet the constraint.

### 6.6 Results so far (2026-11-12; details `asr_aug/synvid/a21/results.md`, rules README A21)
In-home, model alone, word errors summed over seeds 1-5 (5,580 words); reference arm R = 605.

| step | arm | in-home | diff [95 % CI] | reading |
|---|---|---|---|---|
| 2 | R + 100 known-word clips from our own generator (G0) | 641 | +36 [-12, 80] | no change; G0 not carried to step 7 |
| 2b | pre-train on 2,850 G0 clips, then real only (P) | 588 | -17 [-75, 37] | no change; below the -25 bar, no confirm |
| 5 | R + 569 re-captured real clips (F) | 641 | +36 [-8, 77] | no change; closed at this dose |
| 3 | R + 94 LTX-2.5 text-to-video clips (ltx) | 640 | +35 [-11, 82] | no change; open-vocab set harm +16 [1, 34] |
| 3 | R + 50 G0 + 48 LTX-2.5 clips (mix) | 649 | +44 [-7, 92] | no change |

- 2b caveat: P has 2,000 updates in total, R has 1,000; no 2,000-update real-only control was run.
- Step 0 (capture diagnostic): one covariate matters. In-home clips with the mouth far from the frame centre have 2.23x
  [1.28, 3.94] the error rate of clips with the mouth near the centre. Darker crops 1.8x (weak, fails Holm over 11). Scale,
  roll, blur, jitter, missing frames, speed: no. Step 5 is therefore eligible (needs a go). The matching augmentation is
  geometric (off-centre / low-angle framing of real training video), which devcrop's `--rawaug` already implements; no
  record in this plan or the synvid README of it having been tested. That is cheaper than face reenactment and is the
  proposed form of step 5.
- **Step 5 run (arm F, re-captured real video): no change.** 641 vs 605, +36 [-8, 77]; seeds 127 / 113 / 128 / 125 / 148.
  Inside the in-home terciles: off-centre third -17 (272 -> 255), middle +33, centred +20 (descriptive). Not promising, closed
  at this dose.
- Gate G5 outcomes (readability: real clips 0.231, bar <= 0.372, kill > 0.6):
  - Step 1, LTX-2.5 text-to-video: **pass**, readability 0.314, 30/30 labels verified, validity 1.00, sharpness 0.85,
    likeness in band. Its step-3 arm (94 clips) is the `ltx` row above: no gain, same size as G0.
  - Step 10, LTX-2.5 audio-to-video (Higgs driving audio made for the 30 gate sentences, 30/30 exact): **fail, kill**,
    readability 0.753, mouth range and speed below the real band. Closed; step 12 does not run.
  - Step 4, MOVA-720p: **fail, kill**, readability 0.738, 22/30 labels verified (55 % of attempts).
  - Step 11, Wan2.2-S2V-14B: **fail, kill**, readability 0.964. Steps 10 and 11 ran before MOVA was scored (deviation,
    recorded in README A21). In every killed generator the mouth moves less and slower than the patient's.
- **A21 closed (2026-11-13), frozen stop rule: no promising arm.** Every arm that adds clips to the real-only recipe
  points the wrong way (+35 to +44, G0, re-captured real, LTX-2.5, mix); pre-training (-17) is the only one pointing the
  right way and is below the bar with a confounded update count. Source variety (mix) does not help. Of four external
  generators only text-driven LTX-2.5 makes readable patient mouths zero-shot, and its clips do not lower errors.
  Not run by their conditions: 6 / 6b (LTX LoRA, eligible but needs a go), 7, 8, 9, 12. If anything is reopened, the
  cheapest untested question is a 2,000-update real-only control for arm P (2b caveat).
- GPU time used: about 45 GPU-h (steps 0-2b 8, step 5 2.5, LTX gates and arm ~9.5, MOVA gate ~9, Wan gate ~7, LTX a2v ~1.5, mix ~2.5, failed starts ~5).
- Retrain on an extra test set (runs2, 2026-11-13): all arms retrained, scored also on `a21_v34_test` (57 clips from
  the 2026-10-28 session). Nothing promising on any set. P's in-home -17 did not replicate (+25); mix now in-home harm
  +54 [11, 101]; on v34 G0s / P / F point the right way (-12 / -22 / -9) with CIs including 0; the 2,000-update
  real-only control R2k gives -3 in-home, -8 on v34. Details `a21/results.md`.
- Step 6, LTX-2.5 I2V LoRA on 725 patient pool clips (2026-11-14/15, Preyansh: "do it"): **gate fail**, readability
  0.459 vs 0.314 zero-shot (bar 0.372), sharpness 0.626; fine-tuning made mouths less readable. Step 6 closed, no arm
  screened. ~3 GPU-h. Details `asr_aug/synvid/a21/results.md`.
- Step 6 exploratory sweep (2026-11-15): checkpoints 500 / 1000, strength 0.5, lr 2e-5, video-only, rank 128 + FFN, 0.7
  crop: 12 gates, all fail, none below zero-shot 0.314 (best 0.346 at strength 0.5, 0.401 video-only). No LTX
  fine-tune path left. ~17.8 GPU-h.
- ltxL screen (base LoRA step 2000 at 0.5, Preyansh's call despite the gate fail, 2026-11-16): 97 clips, in-home +40
  [-5, 87] (zero-shot ltx +22), v34 -12 [-26, -1], rest no change. Not promising; LTX fine-tune track done.
- Left: nothing by the frozen plan.

## 7. LTX-2.5 video quality: pipeline audit, zero-shot/prompt/timing tests, LoRA review (2026-11-22; responds to the meeting with Tianyu: "understand each part of the pipeline, don't judge everything by WER")

**Nothing in this section has been run.** Goal for this round, set by Preyansh: get the generated *video* right first (contrast,
timing, articulation against real clips of the same sentences); whether it helps WER is a later, separate decision. No
training-WER arm is in this plan. Records in `asr_aug/synvid/README.md` and `a21/results.md` are trusted over meeting notes
(Preyansh, 2026-11-22). GPU: no cap, report use at each checkpoint.

### 7.1 Numbers this plan starts from (existing records + read-only metadata probe, 2026-11-22)
Gate set = heldout30 (30 sentences excluded from all generator training). Judge = zero-shot USR 2.0 Huge, beam 40.
Likeness band = real p10..p90.

| source | readability (USR WER) | sharpness (vs real) | mouth range / speed / s per word | notes |
|---|---|---|---|---|
| real heldout30 | **0.231** | 1.02 | 0.401 / 2.41 / 0.398 | reference; bar 0.372 = real s3ov_train mean + 0.15 (heuristic, not validated) |
| G0, own "DualLip-style" text->mouth, trained from scratch | 0.142 (a) / 0.190 (b) | 0.50-0.52 | 0.313 / 1.61 / 0.347 | reads *better* than real while blurry and slow: judge-prior suspicion |
| LTX-2.5 text+first frame, zero-shot (G5) | 0.314 | 0.85 | 0.366 / 1.89 / 0.587 | active speech 1.46x real, tail silence 0.04 s vs 0.76 s |
| LTX-2.5 audio-driven, zero-shot | 0.753 | 1.26 | 0.231 / 1.31 / 0.418 | killed |
| MOVA-720p / Wan2.2-S2V, zero-shot | 0.738 / 0.964 | 0.82 / 0.87 | mouth range and speed below band | killed |
| LTX-2.5 + LoRA, 725 pool clips, TTS audio | 0.459 | 0.626 | spw above band | sweep of 12 settings: 0.346-0.90, none below zero-shot; best video-only 0.401 |
| LTX-2.5, length 0.232n+1.7 s (A22) / 0.276n+0.69 s (A23a) | 0.372 / 0.557 | 0.785 / 0.726 | spw 0.474 / 0.390 | shorter clip = faster speech but less readable, smaller mouth range |
| LTX-2.5, "fast, brisk pace" prompt (A23b) | 0.355 | 1.32 | spw 0.594 | prompt did not change speed |

Facts found while planning (not yet in any record):
- **Recording devices (inferred from container metadata; no device-model tag in s3/s3ov files):** s3 (240) and s3ov (254 of
  262) are 1920x1080 landscape, H.264 Baseline, encoder "AVC1 Coding", variable ~29.8 fps, `isom` brand: a desktop/webcam
  recorder, most likely the MacBook. v34 (298) and real (117) are 1080x1920 portrait `.mov`, "Core Media", 30 fps, ~8 Mbps:
  iPhone (folder name says 15 Pro). 8 s3ov clips are 25 fps 2.1 Mbps ffmpeg re-encodes (`_normalized_25p`). In-home test
  clips are phone portrait. To confirm: S2 below.
- **All 30 gate first frames come from s3 (MacBook) clips**, while the real heldout30 reference is mixed (s3 8, s3ov 9,
  v34 9, real 4). The zero-shot vs real gap mixes generator loss with device/framing difference.
- Gate first frame = square of side min(W, H) around the mouth, clamped to the frame; in `a_00` the mouth sits at y = 262 of
  1080, so the box is pinned at the top edge and the mouth is not centred. LTX output is 768x768, so the mouth has ~0.71x the
  pixels of a 1080-px source crop before devcrop reduces both to 96x96 grey.
- No gate has ever been repeated with new seeds: every gap in the table above (e.g. 0.314 vs 0.346 vs 0.372) is untested
  for noise.

### 7.2 Already closed, not repeated
Audio-driven LTX, MOVA, Wan2.2-S2V, LatentSync, KeySync (killed); LTX LoRA recipe sweep with TTS audio (lr, rank, steps,
strength, crop 0.7); length-rule pace tests A22/A23a; speed wording in the prompt A23b; all A21 training-WER screens.
The "1 s buffer" question is answered (A22): LTX stretches speech over the whole clip instead of adding silence. What is
*not* closed: side-by-side viewing of those pace outputs, FPS, any other prompt wording, iPhone first frames, gate noise.

### 7.3 Plan (order: S1, S2, S3 together, CPU only; then S4; S5-S6 after S4; S7 after S1 fixes; S8 last)
Metrics for every item ("video metrics"): readability (USR WER, heldout30), RMS contrast and mean brightness of the mouth
crop, sharpness (Laplacian variance vs real), mouth range / speed / s per word (existing `t2m2/g4.py`). All compared to
real clips of the same sentences, split by device where it matters.

| # | item (meeting step) | what it tests | expected effect | cost | done / pass-fail |
|---|---|---|---|---|---|
| S1 | **Stage-by-stage pipeline audit** (1) | For the same 30 sentences, measure video metrics at each stage: (A) raw source clip, (B) 768 first frame given to LTX, (B') 768 LoRA training clip, (C) raw LTX 768 output, (D) devcrop grey 96x96 npz, (E) crf-12 mp4 fed to the judge. Real clips go A -> D -> E through the same code. Also: mouth width in pixels at A vs C, and an h264 round-trip check at E. Contact sheets of one frame per stage for 6 sentences. | Locates where contrast/detail is lost; no metric change by itself | 0 GPU, ~1 day CPU | Done when every stage has numbers for real and generated. A stage is flagged if it drops contrast or sharpness by > 10 % on **real** clips too (our bug, fix it) or only on generated (generator / resolution). Each flagged stage gets a cause, or "unexplained". |
| S2 | **Recording device and quality audit** (5) | Confirm MacBook vs iPhone per session (metadata above + resolution, fps, noise, sharpness and mouth-pixel size of real crops per source). Split existing real heldout30 judge scores by device (17 MacBook / 13 iPhone). | Decides which first frames and which training subset are "good quality" | 0 GPU, ~2 h | Done when each pool session has a device label with the evidence, and per-device real metrics are tabulated. If device is still unclear, the label stays "unknown" and I ask you. |
| S3 | **Side-by-side videos + post-hoc retime** (3) | (a) Same-sentence side-by-side mp4s from existing outputs: real, zero-shot G5, A22, A23a, A23b, LoRA 725, G0 (raw 768 and 96x96 crop). (b) Time-compress the existing zero-shot G5 clips to the real clip's active-speech length (frame resampling, CPU) and re-judge. Tests whether slow speech alone costs readability, or whether the articulation is the problem. | (b): if readability stays ~0.314 at real pace, speed is not what hurts; if it drops toward real, speed matters | 0 GPU for (a), ~0.2 GPU-h judge for (b) | (a) Done when videos exist for at least 6 sentences. (b) Pass = report readability and range at real pace vs 0.314, read against S4 noise. |
| S4 | **Zero-shot baseline, re-run with noise + device-matched frames** (2) | (a) Repeat the G5 zero-shot gate with seeds 3 and 4 (same items) to get gate noise. (b) One change: first frames from iPhone training clips (v34/real, mouth-centred square), same 30 sentences and prompt. | (a) none; (b) better contrast/detail if MacBook frames are part of the loss | ~1 GPU-h per pass, ~3 GPU-h | (a) Gives an SD for readability and each metric; any later difference must exceed 2 SD to count. (b) Lead = metric moves toward real by > 2 SD, compared against the iPhone subset of the real reference. |
| S5 | **Prompt variants, zero-shot** (2) | One change each vs G5, on the frame source S4 picks: (1) articulation: "large, clearly visible mouth movements, articulating every word"; (2) detail: "sharp focus, high detail, natural contrast"; (3) minimal prompt: only the quoted sentence; (4) negative prompt "blurry, low contrast, slow motion, mumbling, small mouth movements" (supported by `ltx_gate.py`). | Range and contrast toward real; P(readability better than zero-shot by > 2 SD) low (A23b showed wording barely moves speed) | ~1 GPU-h each, ~4 GPU-h | Lead = the targeted metric (range for 1, contrast/sharpness for 2) moves toward real by > 2 SD and readability is not worse by > 2 SD. |
| S6 | **Frame rate and duration** (3) | Check LTX-2.5's native training frame rate from the repo/model card (we run 25 fps; sources are ~30 fps, resampled). If native is not 25: generate at native fps and resample to 25. Plus one length setting chosen from S3(b): if retiming kept readability, generate at the real length with the best S5 prompt. | Speed toward real without the A23a readability loss | ~1 GPU-h per arm, ≤ 3 GPU-h | Lead = spw inside the real band (≤ 0.587, ideally near 0.398) with readability not worse than zero-shot by > 2 SD. |
| S7 | **Fine-tuning setup review, written for Preyansh** (4) | A plain explainer of the LoRA run: which modules are adapted (video / audio / cross-modal attention; video-only attn1/attn2/FFN), rank, alpha, lr, steps, first-frame probability, buckets, how text enters (text encoder, frozen or not, trigger word, transcript quoted in caption), what the audio branch learned from retimed TTS. Each field cites the config line. Ends with hypotheses for why every LoRA made mouths less readable. | None (understanding) | 0 GPU, ~0.5 day | Done when you have reviewed it and every field used in the run is explained. Output `docs/investigations/ltx-lora-setup-2026-11.md`. |
| S8 | **LoRA with more and better data, two sets compared** (5) | Video-only LoRA (the sweep's best family) on (a) all non-heldout pool clips without the TTS filter (~887 before crop failures) and (b) iPhone-only subset (~400). heldout30 sentences, all eval roles and in-home excluded as before. Same recipe otherwise; uses any S1 fix, S4 frame choice and S5/S6 prompt/length. Gated against the zero-shot run with the same frames and prompt. | Unknown; past LoRAs all made things worse, so P(better than zero-shot) low | ~2.5 GPU-h each incl. gate, ~6 GPU-h | Lead = readability below matched zero-shot by > 2 SD and sharpness not lower. (a) vs (b) tells whether quantity or quality matters. Runs only after S1 and S7 are done. |
| S9 | **One comparison table + representative videos** (6) | Rows: real, G0, LTX zero-shot (text, audio), MOVA, Wan, LTX LoRA 725 and sweep best, A22/A23, and every S4-S8 row. Columns: model, input (text / audio / first frame), tuning (zero-shot / from scratch / LoRA), training clips, readability, contrast, sharpness, range / speed / spw, in-home WER where one exists. Plus 3-4 sentences of side-by-side video. | n/a | 0 GPU, ~0.5 day | Done when every row has the same columns filled from records (blank, not guessed, where unmeasured). |

- Expected outcome stated before any run: S1/S2 most likely find at least part of the contrast gap in framing/resolution
  (MacBook first frames, 768 output, mouth off-centre) rather than in LTX itself; S3(b) decides whether timing is worth
  fixing; P(any zero-shot variant beats 0.314 by > 2 SD) ~20 %.
- GPU estimate if everything runs: ~17-20 GPU-h. Reported at each checkpoint (after S4, after S5/S6, after S8).
- WER: not in this round. After S9 we decide together whether any video is good enough to try a training arm.

### 7.4 Open questions (need your answer; nothing assumed)
1. Side-by-side videos show the patient's face. Where may they live: cluster only (`/scratch/pa2753/synvid/a24/`),
   also your laptop, also shared with Tianyu (how)? Not in git either way.
2. S4(b)/S8(b) compare against the iPhone part of the real heldout30, which is only 13 clips. Accept that small reference,
   or carve out more iPhone held-out sentences from the pool (which removes them from LoRA training)?
3. S5 prompt list: are the four variants the ones you want, or do you or Tianyu have specific wording?
4. Should this round get its own amendment number (A24) in the synvid README, frozen before the first job, as A21-A23 were?

**Answers (Preyansh, 2026-11-22):** 1. cluster only, `/scratch/pa2753/synvid/a24/`, never in git or on the laptop.
2. use the 13 iPhone clips of heldout30, report CIs. 3. the four S5 variants as planned. 4. no frozen amendment: the plan
adapts to results as they come (each change still written here before the job that uses it). Plan approved.

### 7.5 Added after the pipeline map (2026-11-22, Preyansh: "add them"; map `docs/investigations/synvid-pipeline-map-2026-11-22.md`)
Zero-shot knob tests, one change each vs the G5 gate (same 30 heldout30 sentences, frames, seeds 1/2), run after S4 so the
2-SD noise rule exists; on the frame source S4 picks. ~1 GPU-h each unless noted. Lead = the targeted metric moves toward
real by > 2 SD and readability is not worse by > 2 SD.

| # | knob | what it tests | targeted metric |
|---|---|---|---|
| K1 | pipeline / stage-1 resolution: (a) one-stage `ti2vid_one_stage` at 768; (b) two-stage at 1536 output (stage 1 at 768), downscaled to 768 before devcrop; (c) `ti2vid_two_stages_hq` | is mouth detail / motion lost because motion is made at 384 px? | sharpness, contrast, range; (b) ~3-4 GPU-h |
| K2 | negative prompt = repo default minus "exaggerated expressions", "awkward pauses", "incorrect timing", "speech_ending_short" | does the default negative prompt shrink articulation and stretch speech? | range, spw |
| K3 | auto-duration (DurationHead) instead of our length rule; only if LTX-2.5 duration-head weights are published | does the model's own length give real pace without the A23a readability loss? | spw, readability |
| K4 | 24 fps (model default), resampled to 25 | fps mismatch | spw, readability |
| K5 | guidance: video CFG 2.0 and 4.0; STG off; rescale 0.45 (one per run) | guidance vs contrast and motion size | contrast, range |
| K6 | first-frame CRF 0 (lossless conditioning) instead of 18 | conditioning-frame blur | sharpness at frame 0 |
| K7 | extra patient keyframes as soft guides (`--image PATH IDX STRENGTH guide`, `--keyframe-strength`): 2 open-mouth frames from the same template clip at ~1/3 and 2/3 of the length, strength 0.3 and 0.6 (one run each) | does guiding later frames with real patient mouth shapes widen articulation without copying the wrong words? | range; readability must not worsen |
| K8 | audio-video coupling: `--a2v-guidance-scale` and `--v2a-guidance-scale` 3.0 -> 5.0 and 1.5 (one run each) | does tighter coupling make the mouth follow the generated speech more closely (and at its pace)? | readability, range, spw |
| K9 | distilled LoRA strength in stage 2 (`--distilled-lora-strength-stage-2`) 1.0 -> 0.5 and 0.75 | is the 3-step stage-2 refinement what smooths the mouth? | sharpness, contrast |
| K10 | `--enhance-prompt`: a Gemma instruct model rewrites our prompt into the detailed style LTX was trained on. Needs a separate generative Gemma checkpoint (`--prompt-enhancer-gemma-root`, e.g. Gemma 4 E2B-it) because our text encoder is Gemma 4 with projection; not downloaded, licence may need your acceptance on Hugging Face. Log every rewritten prompt; the whisper exact-match check drops clips whose sentence got paraphrased | does a model-style prompt give sharper, more articulated mouths than our hand-written template? | readability, sharpness, range; also label yield |

K7-K9 added 2026-11-22 (Preyansh: "yes add them"); K10 added the same day (Preyansh: "also add enhance prompt"), from the LTX inference flags. K6 and the devcrop anti-aliasing question are first measured in S1 (no GPU); K6 runs only if S1 shows a frame-0 loss.

### 7.6 Results: S1 pipeline audit + S2 device audit (2026-11-22; `asr_aug/synvid/a24/audit.py`, `audit_report.py`; output `/scratch/pa2753/synvid/a24/audit/` incl. contact sheets, cluster only)
Ran on the Torch login node (nice 19): the CPU queue had no slot until 2026-11-23 18:00. Medians over the 30 heldout30
sentences. "ROI" = mouth region of the full frame resized to 96x96 (comparable across stages); D = devcrop grey crop
(centre 88, what USR sees); E = the crf-12 judge mp4 decoded again. Contrast = grey std, sharp = Laplacian variance.

| stage | contrast | brightness | sharp | mouth px | devcrop scale |
|---|---|---|---|---|---|
| real reference, raw ROI (A) | 25.3 | 87 | 100 | 152 | 0.31 |
| real reference, devcrop (D) / judge mp4 (E) | 24.2 / 24.2 | 86 / 82 | 201 / 193 | | |
| template s3 clip (gives LTX its first frame), frame 0 ROI / whole clip ROI | 20.4 / 21.8 | 84 / 85 | 52 / 73 | 131 / 138 | 0.32 |
| template devcrop (D) | 23.7 | 86 | 185 | | |
| 768 first frame (B) | 20.2 | 88 | 51 | 93 | |
| LTX output frame 0, same ROI as B | 19.6 | 82 | **38** (PSNR vs B 32.3 dB) | | |
| LTX zero-shot, whole clip ROI (C) / first 10 % / last half | 21.1 / 19.0 / 21.1 | 89 / 82 / 90 | 83 / **34** / 91 | 115 / **94** / 116 | 0.39 |
| LTX zero-shot devcrop (D) / judge mp4 (E) | 22.0 / 22.0 | 90 / 86 | 166 / 159 | | |
| LTX LoRA 725 (D) / vidonly s1000 (D) / s2000 w0.5 (D) | 23.0 / 23.6 / 22.4 | | 117 / 111 / 134 | 98-102 | 0.42-0.44 |
| A22 pace / A23a active / A23b fast prompt (D) | 22.1 / 22.7 / 24.5 | | 143 / 144 / **265** | 114 / 109 / **140** | 0.39 / 0.41 / **0.28** |

S2, per source over all pool crops (device inferred from metadata):

| source | device | n | mouth px | devcrop scale | D contrast | D brightness | D sharp |
|---|---|---|---|---|---|---|---|
| s3 | MacBook | 240 | 137 | 0.32 | 23.3 | 86 | 181 |
| s3ov | MacBook | 262 | 152 | 0.28 | 25.5 | 96 | 226 |
| v34 | iPhone | 298 | 162 | 0.31 | 24.4 | 81 | 191 |
| real | iPhone 15 Pro | 112 | 274 | 0.18 | 31.1 | 85 | 178 |

Real heldout30 readability by device: MacBook 0.205 (17 clips), iPhone 0.265 (13 clips); small sets, not tested.

Reading (S1 pass/fail rule: a stage that loses > 10 % on real clips too = our bug):
1. **No pipeline bug found in our own processing.** Real clips keep contrast from raw ROI to devcrop to judge mp4 (25.3 ->
   24.2 -> 24.2). The judge mp4 costs ~4 % sharpness and ~4 grey levels of brightness on real and generated alike (35.4 dB
   PSNR); small, same for both, cause of the brightness shift not checked (likely YUV range).
2. **Contrast gap is mostly the source device, not LTX.** LTX output contrast (21.1 raw ROI, 22.0 devcrop) matches its own
   MacBook template (21.8 / 23.7) within ~7 %. The real reference looks higher-contrast (25.3) because 13 of its 30 clips
   are iPhone (raw ROI 29.1 vs MacBook 23.9). Supports S4b (iPhone first frames).
3. **Frame-0 conditioning loss (generator side):** the first frame LTX returns is 25 % less sharp than the PNG it was given
   (51 -> 38, PSNR 32 dB). The first ~10 % of every LTX clip stays soft (sharp 34 vs 91 in the second half) and the face
   then grows ~23 % (mouth 94 -> 116 px: LTX zooms in / the head moves closer). Real clips do neither. K6 (CRF 0 first
   frame) is therefore eligible.
4. **The G4/G5 "sharpness" metric is confounded with face size.** devcrop shrinks the source face to a 256 px mean face
   with INTER_LINEAR (no anti-aliasing); the more it shrinks, the higher the Laplacian variance of the crop. Across LTX runs
   devcrop sharpness follows the scale almost exactly (scale 0.28 -> 265, 0.39 -> 143-166, 0.42-0.44 -> 111-134). A23b's
   "sharpness 1.32" came from LTX zooming in (mouth 140 px), not from a sharper mouth. At the ROI level, where size is
   normalised, zero-shot LTX (83) is as sharp as its MacBook template (73), not blurrier. Earlier sharpness verdicts
   (G0 0.50, LoRA 0.58-0.64) need re-reading with this in mind; LoRA clips also have smaller faces (scale 0.43).
5. Not explained by S1: the slow speech and smaller articulation (S3 next) and the LoRA sharpness drop beyond face size.

Pending: B' (LoRA training clips vs their source, 5 per source) still running; contact sheets for 6 sentences written to
`a24/audit/sheets/` (patient frames, cluster only).

**Scope change (2026-11-22, Preyansh: "dont use duallip anymore as we are training it from scratch"):** G0 (our "DualLip-style" text-to-mouth generator, trained from scratch) is dropped from this round: no G0 tiles in the S3 side-by-side videos, no G0 row in the S9 table, no G0 runs. Only pretrained generators (LTX-2.5) go forward.

### 7.7 Results: S3 (2026-11-22/23; `asr_aug/synvid/a24/s3.py`, `s3_judge.sbatch`)
**S3(a) side-by-side videos:** 30 sentences x 2 mp4s in `/scratch/pa2753/synvid/a24/s3/sbs/` (cluster only):
`<sid>_crop96.mp4` = devcrop 96x96 grey (what USR sees), real | LTX zero-shot | A22 | A23a | A23b | LoRA 725 | LoRA vidonly;
`<sid>_raw.mp4` = raw mouth region 256 px, real | LTX zero-shot | LoRA 725. A red bar marks a tile that has ended.

**S3(b) retime test:** the 30 zero-shot LTX clips (G5 gate) with the active-speech span resampled to the real clip's
active length (nearest frame = played faster, lead/tail kept; median speed-up 1.46x, range 0.69-2.19), judged exactly as
the G5 gate (job 24140291, l40s, 2 min; the scheduler estimate said Nov 24, it started in ~5 min).

| clips | readability (USR WER) | pooled WER | range / speed / spw |
|---|---|---|---|
| LTX zero-shot, as generated (G5) | 0.314 | 32.7 % | 0.366 / 1.89 / 0.587 |
| **same clips, retimed to real pace** | **0.371** | 40.6 % | 0.355 / 2.12 / **0.398** |
| A22, generated with the shorter length rule | 0.372 | 38.5 % | 0.344 / 1.83 / 0.474 |
| A23a, generated at the real active length | 0.557 | 57.8 % | 0.292 / 1.89 / 0.390 |
| real clips | 0.231 | 23.3 % | 0.401 / 2.41 / 0.398 |

Reading (one run, gate noise not yet measured, S4a):
1. Speed alone costs readability: the same LTX mouth motion, played at real pace, reads worse (0.314 -> 0.371). The slow
   pace was helping the judge, so LTX's mouth shapes carry less information per second than the patient's (real 0.231 at
   the same pace, larger range 0.401 vs 0.355). **The problem to fix is articulation, not timing.**
2. Forcing LTX to *generate* at real length (A23a, 0.557) is much worse than generating long and speeding up (0.371):
   squeezing the generation shrinks the articulation further (range 0.292). Post-hoc retiming is the better way to
   reach real pace if pace matters downstream.
3. So S5 variant 1 (articulation prompt), K2 (negative prompt without "exaggerated expressions"), K7 (open-mouth
   keyframes) and K8 (audio-video coupling) are the most relevant next tests; pure timing knobs (K3 auto-duration, K4
   24 fps) are lower priority.
(The G4 report says "FAIL" only because sets b/d were not run; set a passes the 0.372 bar by 0.001.)

### 7.8 Run list for S4, S5 and K1-K10 (written 2026-11-23 before submission)
Change from 7.3/7.5 (results drive the plan, per Preyansh): the S4 jobs sat on `h100_tandon` with "QOSGrpGRES" (group GPU
cap), so they move to `torch_pr_39_general` (best LevelFS) on `a100,l40s,h100,h200`. S5 and the K runs start **now on the
MacBook gate items (`a21/gate`, the G5 frames)** instead of waiting for the S4 frame choice; if S4 picks iPhone frames, any
knob that leads is re-run on `a21/gate_iphone`. Each run = 30 heldout30 sentences, seed 1, failures retried with seed 2,
judged as in G5. Baseline = G5 zero-shot (0.314) plus S4 seeds 3/5; lead rule unchanged (> 2 SD toward real, readability
not worse by > 2 SD). Generator `a24/code/ltx_run.py` (defaults = `a21/code/ltx_gate.py`); S4 keeps `ltx_gate.py`.
Items built by `asr_aug/synvid/a24/s5_items.py` into `/scratch/pa2753/synvid/a24/items/`.

| run | output `a24/...` | change |
|---|---|---|
| S4 seed3 / seed5 / iphone | `s4/seed3`, `s4/seed5`, `s4/iphone` | seeds 3, 5; iPhone first frames (`a21/gate_iphone`) |
| S5 artic | `s5/artic` | "at a calm, natural pace" -> "with large, clearly visible mouth movements, articulating every word" |
| S5 detail | `s5/detail` | + "Sharp focus, high detail, natural contrast." |
| S5 minimal | `s5/minimal` | prompt = only `The person says: "<sentence>"` |
| K1a / K1b / K1c | `k/k1a`, `k/k1b`, `k/k1c` | one-stage at 768; two-stage 1536 out (stage 1 768) downscaled (area) to 768; HQ two-stage |
| K2 | `k/k2` | negative prompt without the 4 timing/expression terms (`items/k2_neg.txt`) |
| K3 | `k/k3` | DurationHead auto-duration, clamp 1-10 s (weights now downloaded) |
| K4 | `k/k4` | 24 fps (frames from the same length rule at 24 fps) |
| K5 | `k/k5cfg2`, `k/k5cfg4`, `k/k5stg0`, `k/k5resc045` | video CFG 2.0; 4.0; STG 0; rescale 0.45 |
| K6 | `k/k6` | first-frame CRF 0 |
| K7 | `k/k7s03`, `k/k7s06` | 2 open-mouth template frames (max inner-lip aperture in each half) as guides at ~1/3, ~2/3; strength 0.3; 0.6 |
| K8 | `k/k8hi`, `k/k8lo` | a2v and v2a scale 5.0; 1.5 |
| K9 | `k/k9s05`, `k/k9s075` | distilled LoRA strength 0.5; 0.75 |
| K10 | `k/k10` | `--enhance-prompt`, Gemma 4 E2B-it rewriter (downloaded to `models/gemma-4-E2B-it`) |

S8 data (2026-11-23, `asr_aug/synvid/a24/s8_data.py`, `s8_cfg.py`, `s8_train.sbatch`): the 157 gen_train clips the A21
TTS filter dropped are rendered video-only with the A21 crop rule; 41 fail the A21 too-short rule (alignment ends past
the clip), 116 kept. S8a = 725 + 116 = 841 clips; S8b = the iPhone sources (real, v34) of those = 359. Recipe = A21
`vidonly` unchanged (rank 32, attn1/attn2/video FFN, no audio, first frame p=1.0, lr 1e-4, 2,000 steps, ckpt every 500).
Each is gated at steps 1000 and 2000, LoRA strength 1.0 and 0.5 not re-swept (A21 sweep: 0.5 better for the base run;
here strength 1.0 first, 0.5 only if 1.0 is within 2 SD of zero-shot), on the frames the S4 iPhone verdict picks.

### 7.9 Results so far: S4 seed noise changes the baseline (2026-11-23)
G5 zero-shot on the same 30 heldout30 sentences, MacBook (G5) first frames, three seeds:

| seed | readability | sharp | contrast_D | mouth px | range | s/word |
|---|---|---|---|---|---|---|
| 1 (G5 record) | 0.314 | 0.854 | 22.0 | 115 | 0.366 | 0.587 |
| 3 | 0.519 | 1.292 | 24.1 | 134 | 0.281 | 0.589 |
| 5 | 0.488 | 0.814 | 22.3 | 104 | 0.335 | 0.495 |
| SD | 0.090 | 0.217 | 0.9 | 12 | 0.035 | 0.044 |

**The G5 0.314 was a lucky seed; the zero-shot mean is 0.440.** Every earlier single-seed LTX comparison (A21-A23,
LoRA sweep) is inside this noise. Change to the plan (results drive it): the baseline for 7.5 leads is the 3-seed mean,
not seed 1; a knob whose seed-1 run is promising (readability < 0.30, or a targeted metric past 2 SD toward real) is
re-run at seeds 3 and 5 and judged on its own 3-seed mean: lead = the two 3-seed means differ by > 2 x SD x sqrt(2/3)
(readability: > 0.147) toward real. Single-seed (seed 1) runs are screened against seed-1 G5 (same initial noise) with
2 SD; on that screen every seed-1 knob so far except S5 artic and K5 CFG 4.0 reads worse than seed-1 G5 (0.314).
First promotions: S5 artic (seed 1: 0.259, but face larger: mouth 155 px, scale 0.248 vs real 0.306) and K5 CFG 4.0
(seed 1: 0.271, framing unchanged).

S4 frame source: iPhone first frames give 0.527 (seed 1), mouth 187 px, contrast_D 44 (real 24), range 0.21 and speed
1.03 (both far below real). No evidence for iPhone frames -> **MacBook (G5) frames stay** for the K runs and S8.
K3 DurationHead: s/word 0.395 = real (0.398), readability 0.398: same as S3 retiming, real pace alone does not help.
S8 gating (updated after 7.9): MacBook (G5) frames; LoRA strength 1.0, prefix `semg3person `; step 2000 at seeds 1, 3,
5 (judged on its 3-seed mean vs the zero-shot 3-seed mean), step 1000 at seed 1 only (screen vs seed-1 G5). Trainings
moved to `a100_tandon` (`torch_pr_60_tandon_priority`; h200_public estimate was Dec 21); A100-80GB is enough (A21 peak 58 GB).

7.9 addendum (2026-11-23): 3-seed checks. S5 artic 0.362 (paired vs same-seed zero-shot: -0.055, -0.062, -0.118);
K6 CRF 0 0.399 (-0.047, -0.059, -0.019); K5 CFG 4 dropped (seed 3 0.559). Neither passes the 0.147 rule, but both are
better on every seed. Next (results drive the plan): combo C1 = artic prompt + CRF 0 at seeds 1/3/5 (two-stage), and if
K1a one-stage (seed 1: 0.246) holds at seeds 3/5, combo C2 = C1 + one-stage. K10 enhance-prompt dropped: the Gemma
rewriter changed the quoted sentences (19/30 label-verified; e.g. "which I do not know" -> "Which I do know"), 0.553.

### 7.10 Results: S8 video-only LoRAs (2026-11-23)
| run | seed 1 | seed 3 | seed 5 | mean | paired vs zero-shot | ApNet range / speed (real 0.401 / 2.41) |
|---|---|---|---|---|---|---|
| zero-shot | 0.314 | 0.519 | 0.488 | 0.440 | | 0.327 / 1.66 |
| S8a all 841 clips, step 2000 | 0.380 | 0.556 | 0.486 | 0.474 | +0.066, +0.037, -0.002 | 0.481 / 2.28 |
| S8b iPhone 359 clips, step 2000 | **0.204** | 0.375 | 0.412 | **0.330** | -0.110, -0.144, -0.076 | 0.454 / 2.26 |
| S8a step 1000 / S8b step 1000 (seed 1 only) | 0.386 / 0.287 | | | | | 0.470 / 2.36, 0.449 / 2.26 |

Every S8 LoRA makes the mouth move like the patient (ApNet speed 2.2-2.4 vs zero-shot 1.66, real 2.41: speed+ lead),
which the zero-shot knobs never did. Only the iPhone-only set also reads better (consistent on all 3 seeds, mean -0.110,
below the 0.147 rule). Mixing MacBook clips in (S8a) cancels it: hypothesis 4 (mixed devices) supported, hypothesis 3
(TTS audio) not needed to explain it. Next: C3 = S8b LoRA + artic prompt + CRF 0 at seeds 1/3/5 (do the gains stack?).

K1a one-stage at 3 seeds (2026-11-23): 0.246 / 0.342 / 0.278, mean **0.289** vs zero-shot 0.440 (paired -0.068, -0.177,
-0.210): **passes the 7.9 lead rule (> 0.147)**, the first zero-shot knob to do so. Mouth motion unchanged (ApNet speed
1.66, range 0.31), mouth 98 px: the gain is not articulation. Next: C2 = artic + CRF 0 + one-stage, and C4 = S8b iPhone
LoRA + one-stage (the LoRA then runs only at 768, its training resolution: hypothesis 2), each at seeds 1/3/5.

### 7.11 Results: combos and final comparison (S9 table, 2026-11-23)
Full per-run table (all metrics, every run): `asr_aug/synvid/a24/results.md` (from `a24/collect.py`). Readability = mean
per-clip WER capped at 1 (USR 2.0, heldout30, lower is better); 3 seeds each; paired = minus same-seed zero-shot.

| config (3 seeds: 1 / 3 / 5) | readability | mean | paired diffs | rule (> 0.147) | ApNet range / speed | mouth px / scale |
|---|---|---|---|---|---|---|
| real heldout30 | | 0.231 | | | 0.401 / 2.41 | - / 0.306 |
| zero-shot (G5 settings) | 0.314 / 0.519 / 0.488 | 0.440 | | | 0.327 / 1.66 | 118 / 0.372 |
| K1a one-stage | 0.246 / 0.342 / 0.278 | 0.289 | -0.068 -0.177 -0.210 | lead | 0.314 / 1.66 | 101 / 0.414 |
| S8b iPhone LoRA (two-stage) | 0.204 / 0.375 / 0.412 | 0.330 | -0.110 -0.144 -0.076 | no | 0.454 / 2.26 | 99 / 0.428 |
| C3 S8b + artic + CRF 0 | 0.253 / 0.336 / 0.294 | 0.294 | -0.061 -0.183 -0.194 | no (0.146) | 0.482 / 2.54 | 127 / 0.335 |
| C2 artic + CRF 0 + one-stage | 0.226 / 0.275 / 0.260 | 0.254 | -0.088 -0.244 -0.228 | lead | 0.423 / 2.09 | 153 / 0.284 |
| **C4 S8b iPhone LoRA + one-stage** | 0.150 / 0.263 / 0.228 | **0.213** | -0.164 -0.256 -0.260 | **lead** | 0.373 / 1.89 | 99 / 0.445 |

What the video work found (the meeting asked for understanding, not just WER):
1. **Our processing is not the problem** (S1): devcrop and the judge mp4 keep contrast within ~4 %. The contrast gap was
   the source device (MacBook vs iPhone, S2).
2. **Seed noise dominated every earlier LTX comparison** (S4): zero-shot spans 0.31-0.52 over three seeds.
3. **Timing is not what limits readability** (S3, K3): matching real pace (retime, DurationHead) leaves it unchanged.
4. **Most sampler/guidance defaults are not hurting** (K2, K4, K5, K8, K9 all within noise); the prompt enhancer
   rewrites the sentence (unusable); guide keyframes and the iPhone frames make it worse.
5. **The two-stage pipeline is**: generating directly at 768 (one-stage) improves readability by ~0.15 with or without
   the LoRA. Mouth motion does not change, so the gain is mouth detail lost in the 384 px first pass + 2x upsampler.
6. **Fine-tuning fixes articulation** (S8): every LoRA moves ApNet range/speed to the patient's; only the iPhone-only set
   also helps readability (mixed devices cancel it).
7. **Best config: C4 = iPhone-only video LoRA + one-stage, 0.213** (real 0.231). C2 (no fine-tuning) 0.254.

Caveats: (a) C2/C4 were chosen after seeing the other runs on the same 30 heldout30 sentences, so their numbers are
optimistic (winner's curse); a confirmation on sentences never used for selection is needed before using them for WER.
(b) Readability is the USR 2.0 judge's error on generated clips; a value below real does not mean the video is more
real (C4's mouth moves slower than real: speed 1.89 vs 2.41). (c) One-stage costs ~2.3x the GPU time per clip
(L40S: ~5 min vs ~2 min). GPU used for 7.6-7.11: 78 GPU-h of gates/judging (L40S) + 4.5 A100-h LoRA training.
Videos: `/scratch/pa2753/synvid/a24/s9/sbs/<sid>_{crop96,raw}.mp4` + `index.md` (cluster only, patient frames).
S9 videos (built 2026-11-23, `asr_aug/synvid/a24/s9_sbs.py`): 30 sentences x {crop96, raw}; tiles = real | zero-shot
s1, s3 | K1a | S5 artic | S8a | S8b | C3 | C4 (seed 1), WER on each tile. Representative to watch first: `a_02` and `a_05`
(zero-shot 0.40-1.00 -> C4 0.00), `a_13` (real 0.71, zero-shot s3 0.71, S8b/C4 0.00), `a_00` (zero-shot s3 1.00, C4
0.00), `a_12` and `a_22` (hard for every run, real included).

### 7.12 C4 confirmation on unused sentences (written 2026-11-23 before the runs; Preyansh: "Yes, confirm C4")
Why: C4 (S8b iPhone LoRA step 2000 + one-stage) was chosen after seeing ~40 runs on the same 30 heldout30 sentences.
Set `conf40` (`asr_aug/synvid/a24/conf_prep.py`, `/scratch/pa2753/synvid/a24/conf/`): 40 sentences from MacBook (s3,
s3ov) pool clips, 3-12 words, not heldout30, not eval text (pool rule), never spoken in any iPhone clip (so S8b never saw
the sentence or the clip), one clip per text, seed 20261124. Real reference = those 40 MacBook clips. First frames and
lengths by the G5 rule (new seeded s3 templates, seed 20261125). Runs: zero-shot (G5 settings) and C4, seeds 1/3/5
(failures retry seed+1), same judge and post-processing as 7.8. Pass rule fixed now: C4's 3-seed mean readability is
lower than zero-shot's by > 0.147 (the 7.9 rule; noise SD taken from heldout30). Also reported: per-seed paired
differences, C4 minus real, ApNet range/speed. No other config is run on conf40 unless C4 fails and the user asks.
7.12 queue note (2026-11-24): after the Torch outage l40s_public had ~1,650 jobs pending (new-job estimate Nov 28). Each
conf40 run was also submitted on `a100_tandon` (`torch_pr_60_tandon_advanced`) into `<run>_a100`; the first copy to start
runs and its twin is cancelled. The same seed on A100 vs L40S may not give bit-identical noise, so a pair split across GPU
types is slightly less paired; the GPU of each run is recorded in the summary.
7.12 queue note 2 (2026-11-24 03:40): the l40s_public copies were cancelled and replaced with preemptible copies
(`--comment="preemption=yes;requeue=true" --constraint="a100|h100|h200"`; C4 on `torch_pr_60_general`, zero-shot on
`torch_pr_39_general` so both accounts' fair share is used) in the same `<run>` dirs. gate.sbatch resumes from the clips
already made, so a preempted and requeued run loses at most one clip. The `_a100` twins stay; whichever starts first runs.
BigPurple was not used (patient first frames would have to move). zero-shot seed 1 started on A100 at ~02:40.

#### 7.12 result (2026-11-24 06:50): C4 confirmed (PASS)
| seed | zero-shot | C4 | C4 - zero-shot | ApNet speed zs / C4 |
|---|---|---|---|---|
| 1 | 0.321 | 0.181 | -0.140 | 1.72 / 1.96 |
| 3 | 0.532 | 0.203 | -0.328 | 1.61 / 1.88 |
| 5 | 0.555 | 0.269 | -0.286 | 1.72 / 1.79 |
| 3-seed mean | 0.469 | 0.218 | **-0.251** | |
Rule (C4 lower by > 0.147): **PASS**. All 240 clips judged (40 per run, every sentence passed the speech check).
Sentence level (mean over seeds): C4 better on 32/40 sentences, worse on 6, tied 2. Real reference (the 40 MacBook
clips) = 0.158, so C4 is still 0.06 above real on these sentences (on heldout30 C4 was below real, 0.213 vs 0.231; that
was the selection set). The conf40 gap (-0.251) is larger than heldout30's (-0.227), so no sign the C4 win was
selection luck. Clips with WER <= the real clip's: zero-shot 17/13/12, C4 32/27/25 of 40.
Where it ran: zero-shot s1, s5 on A100 (a100_tandon twins, ga040, ga009); zero-shot s3 and C4 s1/s3/s5 on preemptible
H200 (pr_39/pr_60 general; each preempted 1-2 times and resumed from its clips, final nodes gh111/gh102/gh120/gh103).
Pairs at seeds 1 and 5 are split across A100/H200, so those pairs are slightly less paired (7.12 note). Real reference on
ga021/gl003. Table: `asr_aug/synvid/a24/conf_results.md`; clips cluster only at `/scratch/pa2753/synvid/a24/conf/`.
Next step if wanted: use C4 (S8b iPhone LoRA step 2000 + one-stage) as the generator for the synthetic training-data run.
7.12 videos (2026-11-24, `asr_aug/synvid/a24/conf_sbs.py`, CPU job 24425957 on cs621, 4 min): conf40 side-by-sides in
`/scratch/pa2753/synvid/a24/conf/sbs/` (cluster only): per sentence `<sid>_crop96.mp4` (real | zero-shot s1/s3/s5 | C4
s1/s3/s5, judge view), `<sid>_raw.mp4` (mouth at 256 px), `<sid>_full.mp4` (first-frame input | zero-shot s1 | C4 s1, whole
768 frame), `index.md`, `contact.png`. Largest C4 gains: c_19, c_34, c_21, c_01; C4 worse: c_32, c_23, c_30, c_17.
7.12 viewing copies (2026-11-24, Preyansh: "Copy 8, view, delete", then "Keep for now"): 20 side-by-side mp4s (patient
frames) copied to the laptop scratchpad (`.../scratchpad/clips/`, not in the repo) by `asr_aug/synvid/a24/conf_pair.py`
(real | C4 seed 1, face and mouth views; cluster copies in `/scratch/pa2753/synvid/a24/conf/pair/`). Delete when viewing ends.

### 7.13 Next generation changes on top of C4 + two checks from viewing the clips (written 2026-11-24 before the runs; Preyansh: "continue with this")
Preyansh, after watching real | C4 s1: (i) fine detail is still missing (e.g. moustache clarity), maybe irrelevant for
lip-reading, needs confirming; (ii) the generated speaker starts speaking later than the real one, which may lower the
measured mouth speed. Facts to start from: C4 sharpness (median Laplacian var of the 96 grey crop, gen/real) = 0.674 on
conf40 s1; ApNet speed = 95th pct of mouth-opening velocity over the **whole clip** (g4.py `likeness`), so leading/trailing
stillness can pull it down; C4 spw 0.554 vs real ~0.40.

| # | item | what it tests | cost | read-out / rule |
|---|---|---|---|---|
| P1 | **Onset / pace audit** (CPU, `a24/pace13.py`): per clip lead (first active mouth frame), active span, tail, speed over the whole clip and **inside the active span only**, spw; also audio onset of the clip's own soundtrack (energy) to see whether the mouth lags the generated audio. conf40: real, zero-shot s1/3/5, C4 s1/3/5; heldout30: real, zero-shot, C4. | is C4's lower speed a late-start artefact or slower articulation? | ~0.5 h CPU | Late start confirmed if C4 lead - real lead > 0.2 s (median, paired). Slow articulation if active-span speed is still < real by > 10 %. |
| P2 | **Detail test** (judge only): (a) blur the real conf40 judge crops (Gaussian) to C4's sharpness (ratio ~0.67) and to ~0.45, re-judge; (b) sharpen C4 s1 crops (unsharp mask) up to real sharpness, re-judge. | does fine detail (moustache, texture) change what USR 2.0 reads? | ~0.3 GPU-h | Detail irrelevant for the judge if (a) at 0.67 moves real readability by < 0.05 and (b) moves C4 by < 0.05. Caveat: answers for this judge only, not for a model trained on the clips. |
| V1 | C4 + **iPhone first frames** (`a21/gate_iphone` items, S4b) | first frame from the same device as the LoRA data | 3 seeds x ~0.5 H200-h | vs C4 heldout30 (0.150 / 0.263 / 0.228, mean 0.213) |
| V2 | C4 with **LoRA strength 1.25** | more of the LoRA's articulation | 3 seeds | same |
| V3 | **Longer LoRA**: fresh S8b run to 4,000 steps (linear decay over 4,000; resuming the 2,000-step run would restart from lr ~0), gate step 3,000 and 4,000 with one-stage | articulation from more training | ~4.5 A100-h + 6 gates | same |
| V4 | C4 + **video CFG 4.0** (K5 setting, one-stage) | guidance with the one-stage pipeline | 3 seeds | same; low expectation (K5 two-stage null) |

Rules: every V run is on heldout30, seeds 1/3/5, paired vs C4. Readability can hardly improve by the 0.147 rule (C4 is
already below real), so a V run is **better than C4** if its ApNet speed (active-span speed from P1 too) or sharpness
moves toward real by > 10 % with readability not worse than C4 by > 0.147 (3-seed means). A better V is then confirmed
on conf40 (3 seeds) against the existing C4 conf40 runs. If P1 confirms a late start, a fix (trim lead in post, or
"starts speaking right away" in the prompt) is added here before it runs. Placement: H200/A100 preemptible + a100_tandon
twins as in 7.12; CPU work on a preemptible CPU node.

#### 7.13 P1 result: onset / pace (2026-11-24, `a24/pace13.py`, CPU job 24430955 on cs610; table `asr_aug/synvid/a24/pace13_results.md`)
conf40 medians (heldout30 the same pattern): real clip 3.24 s, speech (soundtrack) starts at 0.04 s, mouth active 2.36 s,
still tail 0.84 s. Generated clips are 3.88 s (our length rule), and **their own speech starts at ~0.6 s** (paired vs
real +0.48 to +0.62 s, all 6 runs, zero-shot and C4 alike), then runs to the very end (tail 0.04-0.3 s). So Preyansh's
"starts speaking late" is right, by ~0.5 s. But the late start does **not** explain the slow mouth: inside the active
span only, C4's mouth speed is still 1.81-2.03 vs real 2.46 (paired -0.46 to -0.70); the span itself is ~1.0 s longer
than real (spw 0.53-0.57 vs 0.39). The model stretches the sentence over the whole clip and articulates slower, after a
~0.5 s pause. (The mouth-activity onset is barely later than real, +0.0-0.2 s, because the face already moves in the
pause: mouth "lag" -0.2 to -0.5 s before the voice.) K3 (zero-shot, DurationHead, seed 1) had real s/word but speed 1.84,
so shorter clips alone did not speed the mouth without a LoRA.
Added before running (7.13 rule): **V5 = C4 + DurationHead auto-duration** (K3 setting, `A21_AUTO_DUR="1 10"`), seeds
1/3/5 on heldout30: does the LoRA mouth speed up when the model picks a real-length clip? Same rules as V1-V4. A post-hoc
lead trim is not run: it would move the start but not the speed, and the judge already ignores still frames (S3).

#### 7.13 P2 result: fine detail does not matter to the judge (2026-11-24, `a24/detail13.py`, CPU 24431344 + judge 24431345; `asr_aug/synvid/a24/detail13_results.md`)
On the 96x96 grey judge crops (conf40): blurring the real clips to C4's sharpness (ratio 0.69, Gaussian sigma 0.41 px)
or to 0.45 changes real readability by -0.020 / -0.010 (0.158 -> 0.137 / 0.148); sharpening C4 seeds 1/3/5 up to real
sharpness changes it by +0.014 / -0.006 / -0.030. All below the 0.05 rule: the missing fine detail (moustache, texture)
is not what the USR 2.0 judge uses. Caveat (as planned): this is one zero-shot judge; a lip-reader trained on the clips
could still learn from or be hurt by the texture difference. Sharpness is therefore dropped as a V criterion in practice
(kept in the table); mouth speed is the open gap.

### 7.14 Downstream WER screen with the improved generator (written 2026-11-24 before any job; Preyansh: "Yes, plan it")
Question: do clips from the 7.11-7.13 generator lower the patient model's WER, where every earlier generated set did
not (A21: zero-shot LTX arm `ltx` +22 and LoRA arm `ltxL` +40 in-home errors vs runs2 R, both "no change")? The design
is the A21 step-3 screen unchanged, so the new arm is directly comparable with `ltx` / `ltxL` (same sentences, same
trainer, same R, same reading rule). Only the generator differs.

1. **Generator config, chosen once from the 7.13 V results, before any S100 clip is made:** the V run that 7.13 calls
   "better" with the largest 3-seed ApNet speed (ties: lower readability); if none is better, C4 (S8b iPhone LoRA
   step 2000 at 1.0 + one-stage + prefix `semg3person `). Recorded here with its numbers before generation. If the
   pick needs a 4,000-step checkpoint or auto-duration, those settings are used as gated; if it is V1 (iPhone first
   frames), the S100 first frames are redrawn by the S4b rule from iPhone `gen_train` clips with `random.Random(20261126)`
   (one per sentence, no reuse); otherwise the existing `a21/S100gen` frames (s3 MacBook, seed 20261206) are reused.
2. **Text S100:** the same 100 DailyDialog sentences as arms `ltx` / `ltxL` (`a21/S100gen/items.jsonl`; 3-10 words, all
   words in the `a20_R_train` vocabulary, A18 leak rule against every eval transcript incl. the 193 in-home clips).
   Prompt template and length rule as G5 (unless the pick is V5: DurationHead length).
3. **Generation** (`a24/code/gate.sbatch` with `NOSCORE=1`, output `a24/s100/<arm>`): seed 1, seed 2 for sentences whose
   whisper-large-v3 transcript of the generated audio is not an exact match; clip enters the arm if label-verified and its
   devcrop npz has <= 5 % missing frames (`a21_post.py <dir> train <arm>` -> `a21/man/<arm>.jsonl`). Dropped sentences
   are not replaced; count reported. Judge readability of the S100 clips reported (descriptive; no real reference exists).
4. **Training:** `a21/code/a21_run.sbatch`, `RUNS=runs2 ARM=<arm>`, seeds 1-5: A20 arm-RS recipe, a20_R_train (570 unique
   real clips) + the generated rows, 1,000 updates, decode WiSE 0.75 (1.0 descriptive), beam 10, CTC 0.1.
5. **Readout** (`A21_RUNS=runs2 a21_score.py <arm>`): in-home 193 clips (primary; runs2 R = 598 errors over seeds 1-5) and
   a19_s3_oov, a19_s3ov_test, a19_s3_test, a21_v34_test. Arm - R word errors summed over seeds 1-5, paired clip bootstrap
   4,000 draws. **Promising** = in-home diff <= -25; **harm** = CI lower > 0; else no change. Also read against `ltx`
   (+22) and `ltxL` (+40) descriptively.
6. **Only if promising:** confirm with fresh seeds 6-15 for R and the arm (screen seeds excluded), commit = in-home CI
   upper < 0 and no offline set worse (harm rule). Needs ~20 more training runs; started without asking (pre-registered
   here). If not promising: reported, and the synthetic-video-for-WER question goes back to Preyansh (no further arms
   without a go).
Caveats written now: 100 clips is a small dose (18 % of the real clips); the screen detects about -25 errors on ~598,
so a smaller real gain would read "no change". The generator was chosen on judge readability and mouth likeness, not on WER.
Cost: generation ~3 H200-h, training 5 x ~25 min, scoring CPU; placement as 7.12 (preemptible a100|h100|h200).
7.13/7.14 placement (2026-11-24 17:10, Preyansh: "If torch takes time use bigpurple"): Torch is progressing but
preempting (V2 s1/s3 preempted after ~33 min; 3 jobs running, 9 V gates pending). A BigPurple fallback for **LTX
generation only** is being set up (a100_short, 4x A100 80GB nodes, QOS cap 8 GPUs): LTX-2 checkout + uv env built on a
BigPurple CPU node (job 30161941), the five one-stage model files relayed Torch -> laptop pipe -> BigPurple (no HF token
there; ~4.5 MB/s per stream). Patient data that would move only when a job is switched: the 30 heldout30 first frames
(or S100 frames) and the S8b LoRA weights (trained on patient clips). Raw generated clips are copied back to Torch, where
gate.sbatch resumes (whisper check, devcrop, judge, score) so every result keeps the Torch scoring path.

#### Device shake check (2026-11-24, Preyansh: "are iphone clips shaky and better quality than macbook?"; `a24/shake.py`, CPU job on cs602, `/scratch/pa2753/synvid/a24/shake/summary.md`)
Mouth-centre motion from the devcrop landmarks of every pool clip, in mouth widths (medians over clips):
s3 MacBook jitter 0.012/frame, drift 0.049; s3ov MacBook 0.013, 0.054; v34 iPhone 0.021, 0.069; real iPhone 15 Pro 0.040,
0.108 (roll SD 0.8-1.3 deg everywhere). iPhone clips move ~1.6-3x more frame to frame (handheld phone and/or more head
movement; speech jaw motion and landmark noise are in all four, and landmark noise should be lower on the larger iPhone
mouths). Quality (7.6 S2): iPhone "real" has the largest mouths (274 px vs 137-152) and highest contrast (31 vs 23-26);
v34 is close to MacBook; devcrop sharpness is similar across sources (178-226) and confounded with face size.

#### 7.13 V results so far (2026-11-24 21:20; `a24/v_collect.py`, `/scratch/pa2753/synvid/a24/v/summary.md`; heldout30, seeds 1/3/5, paired vs C4)
| run | readability (mean) | vs C4 | ApNet speed | spw | verdict |
|---|---|---|---|---|---|
| C4 | 0.213 | | 1.89 | 0.574 | reference |
| V1 C4 + iPhone first frames | 0.542 | +0.328 | **0.89** | 0.598 | worse: the mouth barely moves from iPhone frames (zero-shot S4b was worse too) |
| V2 LoRA strength 1.25 | 0.301 | +0.087 | 1.92 | 0.568 | no gain |
| V4 video CFG 4.0 | 0.204 | -0.009 | 1.95 | 0.576 | no gain (same as C4) |
| V5 DurationHead length | 0.347 | +0.133 | 2.01 | **0.429** | no gain: real pace, mouth +6 % only, readability worse |
V1/V4 seeds 3/5 and V4 s1 were generated on BigPurple (A100) and checked/judged on Torch. V3 (4k LoRA steps 3000/4000)
clips are generated on BigPurple; their copy to Torch is waiting for BigPurple to resolve again from the laptop.

#### 7.13 V results final + 7.14 generator pick (2026-11-25, before any S100 clip; `a24/v_collect.py`)
V3 clips (BigPurple A100 gen) were streamed BigPurple -> Torch directly (no laptop copy; laptop on Langone VPN + Torch via
the public NYU gateway `gw.hpc.nyu.edu` ProxyJump), checked/judged on Torch (jobs 24515948-24516035, pr_39 preemptible),
BigPurple copies deleted.
| run | readability s1 / s3 / s5 | mean | vs C4 (paired mean) | sharp | speed | spw | verdict |
|---|---|---|---|---|---|---|---|
| C4 | 0.150 / 0.263 / 0.228 | 0.213 | | 0.70 | 1.89 | 0.574 | reference |
| V3 4k LoRA step 3000 | 0.183 / 0.202 / 0.275 | 0.220 | +0.006 | 0.71 | 1.98 | 0.571 | no gain |
| V3 4k LoRA step 4000 | 0.268 / 0.290 / 0.291 | 0.283 | +0.069 | 0.75 | 1.96 | 0.572 | no gain |
(V1 / V2 / V4 / V5 as in the table above.) No V run reaches +10 % speed or sharpness, so none is "better": all seven
generation changes leave speed 1.89-2.01 (real 2.41) and sharpness 0.67-0.75. Longer LoRA training does not help
(step 4000 worse readability than step 2000/3000).
**7.14 pick by the pre-registered rule: C4** = S8b iPhone LoRA `a24/s8/train_iphone/checkpoints/step_02000` at 1.0,
one-stage, prefix `semg3person `, existing `a21/S100gen` items and frames (s3 MacBook, seed 20261206), G5 prompt and
length rule. ARM name `c4s100`; launched with `a24/code/s100_submit.sh` (gen pr_60 preemptible, training pr_39).

#### 7.14b Second screen arm V4 + what the screen model is (2026-11-25, Preyansh: "What about also trying v4?")
- **Arm `v4s100`**: identical to `c4s100` except video CFG 4.0 (`--video-cfg-guidance-scale 4.0`), i.e. 7.13 V4
  (heldout30 readability 0.204 vs C4 0.213, paired -0.009; speed 1.95 vs 1.89 - equal to C4 within seed noise). Same
  S100 items/frames, seed 1 + retry seed 2, same training (seeds 1-5, runs2) and the same readout rules as 7.14 items 5-6,
  each arm read against runs2 R separately (two arms: no multiplicity correction; a "promising" arm must still pass the
  seeds 6-15 confirmation before anything is claimed). Launched in parallel with `c4s100`.
- **Screen model (answer to "is it Tianyu's best model?"): no, same architecture, cheaper recipe.** Both arms fine-tune
  USR 2.0 Huge visual-only (`models/usr2/vsr_huge_hr.pth`, public checkpoint) with Tianyu's v1.8 code
  (`semg3_phone_v1.8_pa_20261105`), A20 arm-RS recipe: 570 unique real clips (`a20_R_train`) + generated rows, 1,000
  updates, single seed per run, WiSE 0.75. Tianyu's deployed F1 v1.8 = same backbone, soup of 4 + WiSE 0.75 (+ Qwen chain);
  in-home F1 alone 112 errors (10.04 %), chain 81. Our runs2 R averages 598 / 5 = ~120 errors per seed (~10.7 %), i.e.
  close to his single model, so the screen measures the effect on a model of his kind; a confirmed gain would then be
  retested in his full recipe (soup) before it counts for the deployed model.

#### 7.15 Speed / late start status + dose increase (2026-11-25, Preyansh: "is the speed issue and the initial late start issue fixed? ... add increasing the number of generated clips for training")
**Not fixed.** P1 (`a24/pace13_results.md`): generated mouth motion is spread over the whole clip (real: lead 0.08-0.12 s,
active 2.4 s, tail 0.8 s; C4: lead 0.04-0.38, active 3.3-3.8, tail 0.04-0.3; spw 0.55 vs 0.39) and slower inside the
active span (speed_act C4 1.8-2.0 vs real 2.5). None of V1-V5 moved speed by >= 10 % (best V5 2.01, readability worse).
Note: the screen recipe already applies `--aug-speed 0.85,1.15`, which covers part of the gap but not all (C4/real ~0.78).
Candidate fix, **not run without a go**: arm `c4rt` = the `c4s100` clips retimed after generation, no new generation:
trim lead to the real median (0.1 s), resample the active span by real/gen speed_act per clip (~1.25x, capped 1.4x),
keep a 0.3 s tail; then the same 5-seed screen. Cost: CPU retime + 5 x ~25 min training.

**Dose increase (only after the 7.14 readout; pre-registered now):** the S100 dose is 100 generated vs 570 real clips
(18 %). Known-word DailyDialog candidates that pass the A18 leak rule: 227 in total (`a21/prep_report.json`; 100 used).
- Arm `<g>s227`: all 227 known-word sentences (100 existing clips + 127 new, same frame rule seed 20261206 continued),
  generator = the best 7.14 arm (`c4` or `v4`). ~1 H200-h generation + 5 training runs.
- Arm `<g>s570`: 1:1 with real: the 227 known-word + 343 new-word DailyDialog sentences (3-10 words, leak rule,
  `random.Random(20261207)` from `other_candidates`; new words, so this also tests unseen-word coverage, the 16-error
  ceiling in 4.1). ~3-4 H200-h generation + 5 training runs.
Run rule: if both 7.14 arms read "harm", the dose ladder is not run (more of a harmful thing). If at least one is "no
change" or "promising", run s227 then s570 with that generator, same readout rules; a dose effect (s570 < s227 < s100 in
in-home errors) is reported descriptively.

#### 7.15a Arm `c4rt` launched (2026-11-25, Preyansh: "Yes, run retime arm")
Implementation `a24/retime.py` (+ `a24/rt_submit.sh`), fixed before the c4s100 clips exist: per clip, ApNet active span
(pace13 threshold); f = clip(REAL / speed_act, 1.0, 1.4) with REAL = 2.508 (median real speed_act, heldout30 + conf40,
`a24/pace13/pace13.json`); keep 3 frames (0.12 s) before the span, resample the span to round(len/f) frames by
nearest-frame index (no blending), keep 8 frames (0.32 s) after it (last frame repeated if the clip ends sooner); every
per-frame npz array indexed the same way. Training and readout exactly as 7.14 (seeds 1-5, runs2, vs R; also read
against `c4s100` descriptively: c4rt - c4s100 is the effect of timing alone on the same clips).
Dry run on the old `ltxL` clips (97, `a24/logs/rttest_ltxL_retime_summary.json`, test outputs deleted): median f 1.23,
30/97 at the 1.4 cap; active span 3.12 -> 2.72 s; speed_act 2.03 -> 2.20 (real 2.51); spw 0.515 (real 0.39). So the
retime closes about a third of the speed gap and part of the pace gap, not all of it; the trainer's own
`--aug-speed 0.85,1.15` adds to it. Chain: retime CPU job after the c4s100 manifest job (24521706), then 5 trainings,
then score.

Note for the "silence at the end" question (Preyansh 2026-11-25: cut real-clip silence and regenerate, or guide the
generation to stay silent at real duration): earlier results bear on both. (1) Generating shorter clips so speech fills
real time was tested: A23a (generate at real length) readability 0.557 vs 0.371 for generate long + speed up post-hoc
(7.7), and V5 DurationHead 0.347 vs C4 0.213 - squeezing the generation shrinks articulation. (2) Audio-driven LTX
(real-like timing, spw 0.418) read 0.753 (killed). (3) Extra keyframe guides (K7, open-mouth frames at 1/3, 2/3) raised
speed but worsened readability (0.416 / 0.388 vs 0.314). An end-of-clip closed-mouth guide at real duration is untested.

### 7.16 Two goals, and the end-silence gate (written 2026-11-25 before the runs; Preyansh: "Yes, run end-guide gate";
"We have two goals right now, one would be to generate accurate video itself, and the other would be the video which
actually helps WER")
**Goals, kept apart from here on.** Every synvid test names the goal it serves and is judged by that goal's measure.
- **Goal 1, accurate video**: generated clips that look and move like the patient. Measures (heldout30 / conf40 vs real):
  judge readability, sharpness, ApNet speed and speed_act, spw, lead / active / tail timing. Tests: V1-V5 (done), P1/P2
  (done), the end-silence gate below.
- **Goal 2, video that lowers WER**: generated clips that reduce in-home errors when added to training. Measure: the 7.14
  screen (5 seeds vs runs2 R, promising <= -25, harm CI lower > 0, confirm seeds 6-15). Tests: `c4s100`, `v4s100`,
  `c4rt` (running), dose ladder 7.15 (after readout). A goal-1 improvement only becomes a goal-2 arm through this screen.
  Goal-1 gains need not give goal-2 gains (A23: real pace read worse; A18: readable clips gave little WER).

**End-silence gate (goal 1).** Base = C4 (S8b iPhone LoRA step 2000 at 1.0, one-stage, prefix `semg3person `, MacBook
`a21/gate` frames), items variant `endsil` (`a24/s5_items.py`):
- length = real-like rule 8*ceil(25*(0.12 + 0.39*words + 0.8)/8)+1 frames (real median lead 0.12 s, 0.39 s/word, tail
  0.8 s) instead of 0.45*words + 1 s;
- one closed-mouth frame of the template clip (smallest inner-lip aperture in its last 0.8 s, same crop box as the first
  frame) as a soft keyframe guide at the planned end of speech 8*ceil(25*(0.12 + 0.39*words)/8) and at the last frame;
- prompt + "After the sentence, the person stops talking and keeps the lips closed."
- two guide strengths, 0.6 (`es06`) and 1.0 (`es10`), seeds 1/3/5 each (6 x 30 clips, ~10 min each on H100/H200).
Rule (`a24/es_collect.py`): **pass** if 3-seed median tail >= 0.5 s (real 0.76; C4 0.04-0.32) AND 3-seed mean spw
<= 0.49 (halfway C4 0.574 -> real 0.398) AND mean readability - C4 <= +0.147 (the V rule). Speed, speed_act, sharpness,
total length reported. Risk written now: squeezing speech into real time cut readability before (A23a 0.557, V5 0.347).
If a strength passes (both: the one with lower readability), it becomes goal-2 arm `c4es100` (S100 items rebuilt with the
same rule, same 7.14 chain) and is launched without asking; if neither passes, reported and closed.
7.16 placement (2026-11-25 01:50, Preyansh: "you can use bigpurple if required"): the 6 Torch gate jobs sat on
QOSMaxGRESPerUser (general accounts run under QOS gpu48 = 2 GPUs per user; the 2 S100 generations hold both, 15 trainings
queue behind them; tandon accounts estimate a start 2026-11-26 or later). Torch jobs 24524168-73 cancelled while pending;
generation moved to BigPurple a100_short (bp_es06_s{1,3,5} 30178438-40, bp_es10_s{1,3,5} 30178441-43; inputs moved:
endsil items.jsonl + 30 closed-mouth guide PNGs per strength; first frames and LoRA s8b_s2000 were already there).
Raw clips go BigPurple -> Torch directly, Torch resumes the gate (check, retry, devcrop, judge, score), BigPurple copy
deleted. Training for the 7.14 screen stays on Torch (patient training data not moved).
7.14 training placement (2026-11-25 02:10, Preyansh: "Yes, move training"): Torch general accounts allow 2 GPUs per user
(QOS gpu48), so the 15 screen trainings (c4s100, v4s100, c4rt x seeds 1-5) also get BigPurple twins, first start wins
per (arm, seed); the losing twin is cancelled before it writes anything. BigPurple copy of the recipe:
`a24/bp_train.sbatch` (same trainer `v1/code/usr2_ft_v1.py`, Tianyu v1.8 USR2 code, recipe, WiSE 0.75, decode and
roles as `a21_run.sbatch`). Env built on BigPurple with uv from the Torch `envs/usr2` pins (torch 2.4.1+cu121, PL 2.4.0;
ibug face packages left out, crop pipeline only); USR 2.0 Huge checkpoint downloaded from its public Drive id, sha256
42aef587...d318 identical to Torch. Patient data moved (with the OK above): the 1,013 crops the role files point at
(train a20_R_train, val v0_val, eval roles incl. a20_home in-home and 250 of Tianyu's in-home crops), mirrored under
`/gpfs/scratch/pa2753/synvid/mirror/<torch path>` and read via the trainer's DATA_REMAP; each arm's manifest + generated
crops follow when the manifest exists. Results (a0.75 / a1.0 eval dirs) are copied back to Torch runs2 and scored there;
the original afterok score jobs are replaced by score jobs submitted once all 5 seeds are present. GPU type already
varied within runs2 R (a100/h100/h200/l40s), so A100 twins add no new confound.

#### 7.16 result: end-silence gate FAILS (2026-11-25, `a24/es_collect.py`, `/scratch/pa2753/synvid/a24/v/endsil_summary.md`)
| run | readability (s1/s3/s5) | mean | vs C4 | sharp | speed | spw | active (s) | tail (s) | speed_act | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| real heldout30 | | 0.231 | | 1 | 2.41 | 0.398 | 2.46 | 0.76 | 2.51 | |
| C4 | 0.150 / 0.263 / 0.228 | 0.213 | | 0.70 | 1.89 | 0.574 | 3.65 | 0.04 | 1.92 | reference |
| endsil 0.6 | 0.427 / 0.343 / 0.339 | 0.369 | +0.156 | 0.67 | 1.96 | 0.359 | 2.07 | 1.08 | 2.17 | fail (readability, by 0.009) |
| endsil 1.0 | 0.510 / 0.386 / 0.480 | 0.459 | +0.245 | 0.67 | 2.00 | 0.353 | 2.03 | 1.20 | 2.25 | fail (readability) |
Timing is fixed and overshoots: the generated clips now end speech early and stay silent (tail 1.1-1.2 s vs real 0.76;
pace 0.35-0.36 s/word vs real 0.40; active span 2.0 s vs 2.5), and mouth speed inside speech rises 1.92 -> 2.17-2.25
(real 2.51). But readability drops by 0.16-0.25: squeezing speech into a shorter span costs articulation again (as A23a,
V5). Stronger guide = more squeeze = worse. By the pre-registered rule: closed, no `c4es100` arm. Not run (would need a
go): a weaker or later end guide (e.g. strength 0.3, or end of speech at 0.45 s/word) to land on real timing without the
overshoot; the overshoot suggests the guide pulls speech earlier than the planned frame.

#### 7.15a result: `c4rt` (retimed C4 clips) reads HARM on in-home (2026-11-25, `a21/score_runs2_c4rt.json`, score job 24549966)
Arm - runs2 R, word errors summed over seeds 1-5, paired clip bootstrap 95 % CI (WiSE 0.75 = primary; 1.0 descriptive):
| set | R | c4rt | diff | CI | reading | (WiSE 1.0: diff, CI) |
|---|---|---|---|---|---|---|
| a20_home (in-home, primary) | 598 | 636 | **+38** | [4, 74] | **harm** | -5 [-47, 35] |
| a19_s3_oov | 40 | 39 | -1 | [-18, 13] | no change | +1 |
| a19_s3ov_test | 136 | 138 | +2 | [-23, 27] | no change | -4 |
| a19_s3_test | 5 | 5 | 0 | | no change | 0 |
| a21_v34_test (iPhone) | 120 | 102 | -18 | [-31, -6] | (CI below 0) | +4 [-14, 25] |
Per seed in-home: R 120/124/120/123/111, c4rt 134/123/127/124/128. Trainings: all 5 on Torch (twins cancelled).
Read with c4s100 (same clips, not retimed) when it lands: c4rt - c4s100 is the timing effect alone. The v34 gain at
WiSE 0.75 does not hold at 1.0, so it is not read as real.

#### 7.14 result: `c4s100` reads HARM on in-home (2026-11-25, `a21/score_runs2_c4s100.json`, score job 24550056)
| set | R | c4s100 | diff | CI | reading | (WiSE 1.0: diff, CI) |
|---|---|---|---|---|---|---|
| a20_home (in-home, primary) | 598 | 633 | **+35** | [2, 72] | **harm** | -2 [-51, 48] |
| a19_s3_oov | 40 | 40 | 0 | [-12, 10] | no change | +3 |
| a19_s3ov_test | 136 | 136 | 0 | [-25, 21] | no change | +6 |
| a19_s3_test | 5 | 5 | 0 | | no change | 0 |
| a21_v34_test | 120 | 115 | -5 | [-18, 6] | no change | -3 |
Per seed in-home: c4s100 136/117/124/129/127 (R 120/124/120/123/111). Seeds 2-4 trained on BigPurple A100, 1 and 5 on
Torch. **Timing alone (c4rt - c4s100) = +3 in-home: retiming neither helps nor hurts.** The best generator so far (C4)
still adds ~35 in-home errors at WiSE 0.75 (earlier arms: zero-shot `ltx` +22, LoRA `ltxL` +40, both "no change").
At WiSE 1.0 every arm sits at R's level (~640), i.e. the generated rows remove the benefit WiSE 0.75 gives R
(643 -> 598), they do not add errors on top of the plain fine-tune.

#### 7.14b result: `v4s100` and the three-arm readout (2026-11-25, `a21/score_runs2_v4s100.json`, score job 24553169)
| set | R | v4s100 | diff | CI | reading | (WiSE 1.0: diff, CI) |
|---|---|---|---|---|---|---|
| a20_home (in-home, primary) | 598 | 638 | **+40** | [0, 83] | no change (CI lower = 0, the edge of harm) | -14 [-56, 26] |
| a19_s3_oov | 40 | 38 | -2 | [-12, 8] | no change | +5 |
| a19_s3ov_test | 136 | 125 | -11 | [-37, 9] | no change | -9 |
| a19_s3_test | 5 | 5 | 0 | | no change | 0 |
| a21_v34_test | 120 | 106 | -14 | [-28, -2] | (CI below 0) | -7 [-28, 14] |
Per seed in-home: v4s100 126/128/127/129/128. **All three goal-2 arms add 35-40 in-home errors at WiSE 0.75** (c4s100
+35 harm, c4rt +38 harm, v4s100 +40 no change by a hair); none is promising; at WiSE 1.0 all are at R's level. The
offline sets do not move; v34 (iPhone) drifts down in every arm at 0.75 (-5 to -18) but not consistently at 1.0.
Dose-ladder rule (7.15): it runs if at least one arm is not "harm" - v4s100 qualifies only because its CI lower bound is
exactly 0, with the largest point estimate (+40). Running it would follow the letter, not the intent ("more of a
harmful thing"), so the ladder is held for Preyansh's decision (7.14 item 6: not promising -> the question goes back).

### 7.17 Dose ladder with V4 (written 2026-11-25 before generation; Preyansh: "Run larger batch", after the 7.14b readout)
Goal 2. Generator = V4 (C4 + video CFG 4.0, i.e. `--lora a24/s8/train_iphone/.../step_02000 1.0
--video-cfg-guidance-scale 4.0`, one-stage, prefix `semg3person `), the only 7.14 arm not read as harm.
- **Text** (`a24/dose_prep.py`, reproduces `a21_prep.py` exactly and asserts known[:100] == S100): K127 = the other
  127 known-word DailyDialog sentences (all words in the a20_R_train vocabulary; 227 in total); N343 =
  random.Random(20261207).sample of the sentences with at least one new word (same 3-10 words + A18 leak rule).
- **Items**: as `a21_gate_prep.py S100` (same prompt, 0.45 s/word + 1 s, first frame = frame 0 of a MacBook s3
  a20_R_train clip, mouth-centred 768 px); templates = the 217 candidates shuffled with random.Random(20261208),
  round-robin (each used 2-3 times). 470 new items in 8 interleaved chunks `a24/dose/items_c0..7`.
- **Generation**: `gate.sbatch` NOSCORE=1 per chunk (seed 1, whisper check, retry seed 2, devcrop), Torch preemptible
  a100|h100|h200; manifests per chunk via `a21_post.py train`, merged by `a24/dose_merge.py`:
  `v4s227` = v4s100's 97 rows + K rows; `v4s570` = v4s227 + N rows (sentences failing the whisper check are dropped,
  not replaced; counts reported).
- **Training / readout**: as 7.14 (a21 recipe, runs2, seeds 1-5, Torch + BigPurple twins, first start wins), each arm vs
  runs2 R with the 7.14 rules (promising <= -25 in-home, harm = CI lower > 0); s227 - v4s100 and s570 - s227 reported
  descriptively as the dose effect. Both arms run in parallel (generation shared).
- Written now: the prior is poor (all three 100-clip arms +35-40 in-home at WiSE 0.75); a dose that makes it worse is a
  clear answer too. If s570 is promising, seeds 6-15 confirm (7.14 item 6).

### 7.18 Tianyu's split and recipe as the base for every arm: real-clip control + synthetic on top (written 2026-11-25 before any training job; Preyansh: "Run both tests", then "can we keep the train/val/test splits same as tianyu so that there is no difference due to that. On top of that we can add more and more synthetic clips if required")
Why: the 7.14 screen (R) differs from Tianyu's delivered F1 v1.8 in the split (60 v0_val clips taken out of training,
v0_val instead of val65), seeds (one seed vs a soup of 4) and decoding (no Qwen re-rank); code, starting checkpoint
(same 7.6 GB file), augmentation and schedule were already his. R vs R+synthetic shared all of that, so the +35-40 was
the synthetic rows in that recipe; whether it holds in his full recipe is open. From now on every arm uses his split.
- **Split (`a25/code/a25_prep.py`, roles in `a25/split/roles`)**: Tianyu `s3deliver` roles, same rows and order:
  `t_s3_train` 240, `t_s3ov_train` 262, `t_real_all` (117 real phone clips minus any without a crop; count reported),
  `t_val65` (dc_s3_val 30 + dc_s3ov_val 35) for checkpoint choice. Video = our re-crops with his `devcrop.py` (his
  crop files are not readable to us); val65 re-cropped now (65 clips). Tests: in-home 193 / 1,116 words (primary, his
  `dc_home_all`), test53, OOV50, test30, v3.4 test57. His 3-fold real-clip CV is not repeated (real clips are training).
- **Recipe (`a25_t.sbatch`)**: his `s3d_ft.sbatch` + final_real4_augall flags exactly: `--train-role t_s3_train
  --extra-train-roles t_s3ov_train t_real_all*4`, 1,000 updates, accum 4, lr 2e-5, warmup 100, augall
  (speed 0.85-1.15, trunc 0.3, affine 4,3,0.05, photo, video-aug), val65, seeds 1, 3, 7, 42. Extra rows (x1) by
  `--extra-train-jsonl`. Per seed: WiSE 0.75 and 1.0 evals. Soup (`a25_soup.sbatch`, his `s3d_soup.sbatch`): uniform
  average of the 4 seeds, then WiSE 0.75 (= the delivered F1 recipe) and 1.0. Beam 10, CTC 0.1, n-best 20 kept.
- **Chain (`a25_chain.py`)**: v1.8 re-rank on the in-home n-best: first 10 distinct candidates, vsr + 0.5 * Qwen2.5-0.5B
  (rev 060db649, fp32) lm(c | App context <= 45 words), text built with his `home_lm.py` code. No in-beam word fusion
  (optional on the phone), so the reference is F1 + this re-rank on F1's plain beam n-best (from his files), not 81.
  Validation: our LM scores vs his `lm/F1_c01b10_v3` (max |diff| reported); F1 re-rank errors with his vs our scores
  must agree within 2.
- **Arms** (4 seeds each):
  - `T0` = his recipe, no extra rows (the base; reproduction check).
  - `T1` = T0 + v4s100 (97 V4 synthetic clips, the 7.14b arm) - the synthetic question in his pipeline.
  - `TR97` = T0 + 97 real v3.4 phone clips (random.Random(20261209) from the eligible ones) - positive control: what
    97 extra real clips of new sentences do. Eligible = t2m2 pool v3.4 clips whose text is not in any test / val role
    or the T training text, one clip per text.
  - `TRall` = T0 + all eligible v3.4 clips (real-data dose).
  Caveat: v3.4 was recorded on the phone on 2026-10-28, the same day as many in-home clips, while the synthetic first
  frames are MacBook s3 frames; the v3.4 test57 is not a clean read for TR arms (same session).
- **Readout** (arm - T0, in-home word errors, paired bootstrap over clips, 10k):
  1. per seed at WiSE 0.75, summed over the 4 paired seeds (as 7.14);
  2. soup + WiSE 0.75 alone; 3. soup + WiSE 0.75 + chain (**primary for the deployed system**).
  help = CI upper < 0; harm = CI lower > 0; else no change. Offline sets reported, same rule.
- **Reproduction gate**: T0 soup alone on in-home within 112 +- 12 errors (F1 = 112). If it fails, stop and report
  before reading any arm.
- **Interpretation**: TR97 helps and T1 does not -> the generated video, not the pipeline, is the problem. TR97 does
  not help either -> 97 clips are below what the test can see; the dose ladder is the next step.
- **Dose ladder (7.17) moves onto this base.** Generation of the 470 V4 items starts now (Torch, no training; the 7.17
  R-split training section is dropped). T + v4s227 and T + v4s570 train (seeds 1, 3, 7, 42, same readout) unless T1
  is harm in both readout 1 and readout 3.
- **Also, descriptive (0 training)**: the chain applied to the 7.14 screen runs (R, c4s100, c4rt, v4s100; runs2 seeds
  1-5, WiSE 0.75) - does the +35-40 survive re-ranking.
- **Placement / cost**: T0 + T1 on BigPurple (8 GPUs at once, one wave; soup there), TR97 + TRall on Torch preemptible
  (soup there); the chain runs on Torch. 16 trainings + 4 soups + chain jobs, ~30 GPU-h.
- **Chain validation (2026-11-25, before any a25 result)**: on F1's plain n-best (112 errors) the re-rank gives 85 with
  Tianyu's LM scores; ours in fp32 gave 89 (|lm diff| mean 0.13, max 1.9: fails the +-2 rule), in bf16 85 (= his; his
  `home_lm.py` scores in bf16 on GPU). Change: the chain uses bf16 (`a25_chain.sbatch` default). 85, not 81, is the
  no-fusion reference. Screen runs re-ranked in fp32 first (descriptive): R 474 (seeds 1-5) vs c4s100 495, c4rt 516,
  v4s100 493; redone in bf16 for the readout.

### 7.18 Result (2026-11-25, `a25/score.json`, job 24603502)
**Reproduction gate PASS**: T0 soup + WiSE 0.75, model alone: in-home 117 (F1 112), OOV50 8/228 (F1 8/228), test53
24/346. With the re-rank: T0 93 (F1 plain + same re-rank: 85).
In-home word errors, arm - T0 [95 % CI], 1,116 words (per seed = sum of seeds 1/3/7/42):

| arm | per seed a0.75 | soup a0.75 | **soup a0.75 + chain (primary)** |
|---|---|---|---|
| T0 | 488 | 117 | **93** |
| T1 = +97 synthetic (v4s100) | +29 [-5, 64] no change | +3 [-8, 14] no change | **+0 [-9, 9] no change** (93) |
| TR97 = +97 real v3.4 | +40 [9, 71] harm | +1 [-9, 9] no change | **+2 [-6, 9] no change** (95) |
| TRall = +296 real v3.4 | +9 [-36, 53] no change | -1 [-16, 14] no change | **-3 [-18, 11] no change** (90) |

- **Synthetic is neutral in Tianyu's pipeline**: 0 errors difference after the soup and the re-rank. The 7.14 "+35-40"
  was a per-seed single-model effect, and the same per-seed readout calls 97 *real* clips harm (+40).
- **The positive control does not help either**: 97 or 296 real phone clips of new sentences do not move in-home
  errors after the soup (+1, -1) or the chain (+2, -3). At this scale the in-home test cannot see a gain from new
  sentences, real or generated, so 97 synthetic clips could not have shown one.
- Screen runs re-ranked (bf16, seeds 1-5 vs R 474): c4s100 +25 [-6, 55], c4rt +42 [11, 76] harm, v4s100 +17
  [-23, 60] - the re-rank shrinks but does not remove the single-model gap.
- Per-seed variance: T0 seeds 119-124; every arm with extra x1 rows spreads 115-138 (val65 picks steps 400-1000).
  Single-model readouts are not reliable for this question; the soup is what is deployed.
- **Dose ladder (7.17 on this base)**: T1 is not harm in readout 1 or 3, so T + v4s227 and T + v4s570 train
  (seeds 1/3/7/42, BigPurple, same readout) when generation finishes. Caveat written now: TRall (296 real) shows no
  gain, so a gain from 570 generated clips is unlikely; the ladder tests dose, not the 97-clip question.
- Dose generation done 2026-11-25 14:20: 435 of 470 new items passed the whisper check (8 chunks, 53-57 each).
  Arms: `v4s227` = 219 rows (97 + 122 known-word), `v4s570` = 532 rows (+ 313 new-word); names kept from 7.17.
  (Merge job first failed: `dose_merge.py` was not synced to Torch; rerun 24611371.)

### 7.18 Dose-ladder result (2026-11-25, `a25/score.json`, job 24627310)
In-home word errors, arm - T0 [95 % CI] (T0: per seed 488, soup 117, soup + chain 93):

| arm (synthetic rows) | per seed a0.75 | soup a0.75 | **soup a0.75 + chain (primary)** |
|---|---|---|---|
| v4s100 (97) | +29 [-5, 64] | +3 [-8, 14] | **+0 [-9, 9]** |
| v4s227 (219) | +29 [-8, 69] | +11 [0, 23] | **+9 [-7, 27]** no change |
| v4s570 (532) | +51 [4, 101] harm | +15 [3, 28] harm | **+7 [-11, 26]** no change |

Offline sets: no change for either arm (test53 +1 / +4, OOV50 +2 / 0, v3.4 test +3 / +3).
**Reading: more generated clips make the model worse, not better** (soup 117 -> 120 -> 128 -> 132 with 0 / 97 / 219 /
532 clips; per-seed spread of v4s570 is tight, 133-138, so it is not seed noise). The re-rank hides part of it (no
change at the primary readout), but nothing points to a gain at any dose; 296 real phone clips also gave none (TRall).
Goal 2 (synthetic video that helps WER) has no positive result on Tianyu's pipeline with the current generator.

### 7.19 Last synthetic test: pre-train on synthetic, then Tianyu's recipe (written 2026-11-25 before any job; Preyansh: "yes" to "Pre-train on the 532 synthetic clips, then fine-tune with Tianyu's recipe, with a control that has the same number of updates")
Why: mixing generated clips into training does not help at any dose (7.18). A pre-train stage can teach new
word-to-lip mappings and then let the real-data fine-tune remove the generated-video look. Old P arm (A20 split) was
-17 [-75, 37] with no matched control. This is the clean version; if it is not "help", goal 2 closes.
- **Arms** (`a25/code/a25_p.sbatch`, Tianyu split, seeds 1/3/7/42; stage 2 = the 7.18 recipe exactly from a stage-1
  checkpoint, 1,000 updates, val65, WiSE with the released USR 2.0; soup + WiSE 0.75 by `a25_soup.sbatch`):
  - `PS`: stage 1 = the 532 V4 synthetic clips only (role `t_syn570` = `a25/man/v4s570.jsonl`), same flags, 1,000
    updates, checkpoint on val65 -> stage 2. **The arm Preyansh asked for.**
  - `PM`: stage 1 = the existing 7.18 v4s570 run (T train + 532 synthetic) -> stage 2 (secondary).
  - `PC`: stage 1 = the existing 7.18 T0 run (T train only) -> stage 2. **Matched control** (2,000 updates in total,
    like PS and PM).
- **Readout** (`A25_BASE=PC a25_score.py PS PM`): arm - PC in-home, the three 7.18 readouts (per seed a0.75, soup
  a0.75, soup a0.75 + chain); **primary = PS - PC, soup + chain**. help = CI upper < 0, harm = CI lower > 0, else no
  change; offline sets reported. PC - T0 descriptive (what 1,000 more real updates do).
- **Decision**: PS "help" at the primary readout -> confirm with seeds 11/13/17/19 before anything else. Otherwise
  goal 2 (synthetic video for WER) closes; goal 1 continues only if Preyansh wants it for its own sake.
- **Placement**: BigPurple (stage-1 checkpoints of T0 and v4s570 are there; 12 trainings + 3 soups, ~10 GPU-h,
  ~2.5 h wall on 8 GPUs); chain + score on Torch as 7.18.

#### 7.19 result: PS reads NO CHANGE at the primary readout; goal 2 closes (2026-11-25, score job 24657024, `a25/logs/a25_score_p_24657024.out`)
Reproduction gate PASS (T0 soup in-home 117, F1 112). Arm - PC, in-home word errors [95 % CI], paired clip bootstrap:

| arm | per seed a0.75 (sum of 4) | soup a0.75 | soup a1.0 | soup a0.75 + chain |
|---|---|---|---|---|
| PC (control) | 491 | 125 | 113 | 91 |
| `PS` synthetic-only stage 1 | +11 [-22, 46] | -4 [-12, 4] | +16 [0, 32] | **+1 [-12, 15] (primary: no change)** |
| `PM` T + synthetic stage 1 | -33 [-70, 1] | -11 [-22, -1] (help) | -8 [-24, 5] | -5 [-16, 5] |

PC - T0 (what 1,000 more real updates do, descriptive): per seed +3 [-29, 34], soup +8 [-3, 19], chain -2 [-14, 9].
- **Decision (as pre-registered): goal 2 (generated video for WER) closes.** PM's soup a0.75 -11 is one of 10 secondary
  readouts (2 arms x 5), its CI upper is -1, and it does not carry through the chain (-5 [-16, 5]); not confirmed, no
  follow-up unless Preyansh asks.

### 7.20 Two last goal-1 checks on C4 (written 2026-11-25 before any job; Preyansh: "run both untested checks")
Goal 1 only. Both runs = C4 settings (S8b iPhone LoRA step 2000 at 1.0, one-stage, prefix `semg3person `, G5 length rule,
default guidance) with one change, heldout30, seeds 1/3/5 (failures retry seed+1), judged as 7.8, paired vs C4
(0.150 / 0.263 / 0.228, mean 0.213).
- **V6 iPhone first frames with a MacBook-sized face.** Found while planning: the V1 / S4b items (`a21/gate_iphone`) used
  only `real` (iPhone 15 Pro) templates, because their filter kept a20_R_train clips and v34 is not in it. Face size in
  the 768 frame, K = 768 / (crop side x devcrop affine scale): MacBook gate median 2.265 (p10-p90 2.17-2.33); V1 3.52
  (1.55x). v34 iPhone clips at the same full-width crop give 1.03x (median). Items `a24/items/v6iphone`
  (`a24/code/v6_items.py`, CPU job): the `a21/gate` items with only the first frame replaced. Template = v34 pool clip
  with role gen_train and text not in heldout30 (289 candidates), `random.Random(20261205).sample` of 30; frame 0, square
  centred on the mouth (inverse devcrop affine, as a21_gate_prep), side = min(min(W, H), 768 / (2.265 x scale)); per-item
  face ratio (K / 2.265) reported. The LoRA saw these v34 clips in training, as V1's templates.
- **V7 articulation prompt on C4.** Items `a24/items/artic` (MacBook gate frames; "at a calm, natural pace" -> "with
  large, clearly visible mouth movements, articulating every word"; zero-shot S5 artic 3-seed 0.362 vs 0.440, never run
  with the LoRA + one-stage).
- **Rule (7.13, unchanged, `a24/v_collect.py`):** better than C4 if the 3-seed mean ApNet speed or sharpness rises by
  >= 10 % and mean readability is not worse than C4's by > 0.147. Also reported: readability lower than C4 by > 0.147.
  A better run is confirmed on conf40 (3 seeds, vs the existing C4 conf40 runs) before any goal-2 use; goal-2 use needs a go.
- **Placement:** Torch preemptible `a100|h100|h200|l40s`, V6 on torch_pr_39_general (LevelFS 0.24), V7 on
  torch_pr_60_general (0.13); items job on a CPU node. ~6 runs x 1-2.5 GPU-h.
- Launched 2026-11-25 19:20: items job 24652220 (cs607, done): 30 items from 289 candidates, face ratio median 1.05
  (range 1.00-1.12; 29 of 30 at the full 1080 width, i.e. v34 faces are at most 12 % larger than MacBook, vs 1.55 in
  V1). Gates V6 24652240 / 24652243 / 24652247 (pr_39), V7 24652241 / 24652244 / 24652248 (pr_60), seeds 1 / 3 / 5.

#### 7.20 result (2026-11-25 22:21, `a24/v_collect.py` -> `a24/v/summary.md`; heldout30, 29/29/29 clips kept per seed)

| run | readability s1 / s3 / s5 | mean | vs C4 (paired, per seed) | sharp | speed | s / word | verdict (7.13 rule) |
|---|---|---|---|---|---|---|---|
| C4 (reference) | 0.150 / 0.263 / 0.228 | 0.213 | — | 0.70 | 1.89 | 0.574 | — |
| V6 v34 iPhone frames, MacBook-sized face | 0.276 / 0.310 / 0.356 | 0.314 | +0.126 / +0.048 / +0.128 (+0.100) | 0.53 | 1.84 | 0.576 | no gain |
| V7 "large, clearly visible mouth movements" prompt | 0.243 / 0.279 / 0.191 | 0.237 | +0.093 / +0.016 / -0.037 (+0.024) | 0.75 | **2.38** | 0.600 | **better** (speed +26 %) |

Real heldout30: readability 0.231, speed 2.41, s / word ~0.40.
- **V6**: matching the face size does not rescue iPhone first frames: worse on every seed (+0.100), sharper-looking
  source but lower sharpness ratio (0.53) and no faster mouth. The V1 failure was not only face size; MacBook first
  frames stay the best source for this LoRA. Bears on any in-home first-frame test (in-home faces are iPhone, ~1.3x
  MacBook size even at full width).
- **V7**: mouth speed 2.38, about the patient's 2.41, at a small readability cost (0.237 vs C4 0.213; real 0.231).
  Seconds per word do not improve (0.600 vs 0.574): the mouth moves faster and wider, but the sentence is still spread
  over the whole clip. By the 7.20 rule, V7 must be confirmed on conf40 (3 seeds vs the existing C4 conf40 runs)
  before any use; goal 2 is closed (7.19), so the confirmation is goal-1 work and waits for Preyansh.

#### 7.20b V7 confirmation on conf40 (written 2026-11-26 before any job; Preyansh: "Yes, confirm V7")
- Items `a24/items/conf_artic` = `a24/conf/gate` (40 sentences outside C4's training, one MacBook first frame each) with
  the V7 prompt change only (`s5_items.py ... artic`). Runs `a24/conf/v7_s{1,3,5}`, C4 settings (S8b step 2000 at 1.0,
  one-stage, prefix `semg3person `). Paired vs the existing `a24/conf/c4_s{1,3,5}` (or their `_a100` twins).
- Rule (7.13, unchanged): confirmed if the 3-seed mean ApNet speed or sharpness is >= 10 % above C4's on conf40 and mean
  readability is not worse than C4's by > 0.147. Also reported: per-seed readability difference, s / word, real 0.158.
- Placement: Torch, account `torch_pr_39_tandon_advanced` (LevelFS 25.9 vs 0.26 / 0.12 for the general accounts),
  partitions `a100_tandon,h100_tandon` (no B200), 9 h limit; collector `a24/v7_conf_collect.py`.
- Submitted 2026-11-26 05:54: jobs 24715891 / 24715892 / 24715893 (seeds 1 / 3 / 5), PENDING (Priority); both tandon
  partitions full (15/15 H100, 43/43 A100 nodes allocated, 541 jobs pending).
- Queue rule (Preyansh 2026-11-26: "Yes, after 1 h"): if a seed is still pending at ~06:55, add a preemptible twin
  (`--comment="preemption=yes;requeue=true" --constraint="a100|h100|h200"`, general account picked by fairshare, no B200)
  into `a24/conf/v7_s{s}_pre`; the first copy of each seed to start runs and its twin is cancelled before it writes clips.
  The collector reads `v7_s{s}`, `_a100` or `_pre`. Same settings, so only the GPU type can differ (as in 7.12).
- 06:55 all three still pending -> twins submitted 06:57 on `torch_pr_39_general` (LevelFS 0.27 vs pr_60 0.12):
  24719959 / 24719960 / 24719961 (`a24_conf_v7_s{1,3,5}_pre`). Watcher cancels the pending twin of whichever copy of a
  seed starts first (tandon copy kept if both start in the same poll).

#### 7.20b result (2026-11-26 09:01, `a24/v7_conf_collect.py` -> `a24/conf/v7_summary.md`; conf40, 40/40 clips judged per run)
Twins 24719959-61 started 07:31 on H200 gh115 (no preemption, 1 h 27 min each); tandon copies cancelled. C4 baseline =
`a24/conf/c4_s{1,3,5}` (2026-11-24, preemptible H200, 7.12), so both arms ran on H200.

| seed | readability C4 / V7 | V7 - C4 | sharp C4 / V7 | speed C4 / V7 | s / word C4 / V7 |
|---|---|---|---|---|---|
| 1 | 0.181 / 0.131 | -0.051 | 0.67 / 0.72 | 1.96 / 2.45 | 0.554 / 0.594 |
| 3 | 0.203 / 0.284 | +0.081 | 0.64 / 0.68 | 1.88 / 2.51 | 0.528 / 0.587 |
| 5 | 0.269 / 0.167 | -0.103 | 0.78 / 0.85 | 1.79 / 2.50 | 0.566 / 0.607 |
| mean | 0.218 / 0.194 | **-0.024** | 0.70 / 0.75 (+8 %) | 1.88 / **2.49 (+33 %)** | 0.549 / 0.596 |

Real conf40: readability 0.158, speed 2.29, s / word 0.394.
- **Rule 7.13: CONFIRMED** (speed +33 % >= 10 %; readability not worse, -0.024 within 0.147). Speed is up on every seed
  (+0.49 to +0.71); readability differences go both ways by seed (-0.103 to +0.081), so readability is unchanged within
  seed noise (heldout30 +0.024, conf40 -0.024). V7 mouth speed is now near real (2.49 vs 2.29; C4 1.88).
- Unchanged: seconds per word (0.596 vs C4 0.549, real 0.394): the sentence still fills the whole clip.
- V7 replaces C4 as the goal-1 generator setting. Goal 2 stays closed (7.19); any V7 training test needs a go.
- Report page v12 (2026-11-27, Preyansh: "Add to report"): V7 in "In short", section 1 table (heldout30 + conf40 rows),
  section 3 prompt table, a section 4 "One fix that worked" paragraph + conf40 table, a section 8 "Not tested" line,
  footer sources 7.1-7.21. Numbers only, no new videos or sentence texts.

Report page (2026-11-25, Preyansh: "Embed videos"): a private claude.ai report artifact answering the nine review questions
holds 4 patient side-by-side videos, copied from the cluster: `a24/conf/pair/c_19_{real,mouth_real}_c4s1.mp4` (real |
C4, conf40) and `a24/report/speed_a_06_V5auto-duration_s1{,_mouth}.mp4` (real | C4 | V5 on one heldout30 sentence: speed
2.90 / 2.08 / 2.77, all WER 0; picked by `a24/speed_pair.py`). Laptop copies are in the session scratchpad
(`report_videos/`), not in the repo. 2026-11-25 (Preyansh: "can you add the sentences spoken in the videos also to the artifact"): the two sentences of these videos (conf40 c_19, heldout30 a_06) are now on the page; no other sentence text. Report v9 (2026-11-25, Preyansh: "Add a video where the mouth speed/length/start time of generated clip is close to the real one but WER is bad"): 2 more videos, `a24/report/timing_bad_a_09_endsil06_s1{,_mouth}.mp4` (real | endsil 0.6 s1, heldout30 a_09; speed 2.36 vs 2.35, start 0.04 vs 0.08 s, speech 1.52 vs 1.80 s, length 2.60 vs 2.84 s; judge WER 0.50 vs real 0.00), picked by `a24/timing_bad_pair.py` (rule fixed before looking: 5 of 338 clips match, mean WER 0.225), with its sentence and both lip-reader readings. Speed vs WER over all 350 clips: `a24/speed_wer.py` -> `a24/report/speed_wer.json` (within +-10 % of real speed 0.369 vs slowest 0.290; per sentence +0.13 [-0.02, 0.28]). Report v10 (Preyansh: "remove this Side by side: real vs fastest readable clip"): the real | C4 | V5 speed video (a_06) and its sentence removed from the page and its files deleted from the artifact; 4 videos remain.

### 7.21 Is in-home a separate domain? Existing runs with vs without in-home training clips (0 GPU, 2026-11-25; Preyansh: "Can we check what is the WER on test with/without the in home training clips if such a run already exists?")
Read-only re-scoring of Tianyu's existing per-clip predictions (`/scratch/th3482/Dysarthric_ASR/runs/s3v34/home_eval_v1/bp/`),
scripts `asr_aug/synvid/errbreak/homeshift_hw2.py` and `homeshift_cls.py`. In-home errors / 1,116 words, summed over seeds 7+1,
paired clip bootstrap 10k. No new training.
- **HW2, random 5-fold CV over the 193 in-home clips** (split `semg3_rcv_20261109_v1`; train = s3 + s3ov + real x4 + v34 298,
  with or without the other folds' ~154 home clips x4; F1 recipe, 1,000 updates). WiSE 0.75:
  spoken targets `rh4sp - rc0sp` **-38 [-68, -10]** (help); normalised targets `rh4 - rc0` -14 [-35, +7] (no change; rh4 seed 7
  fold missing, 155 clips). Half-home `hx/rh4sp_homeh - rc0sp` -23 [-46, -1]. WiSE 1.0: -60 [-92, -30] and -9 [-37, +19].
- **Where the spoken-target gain sits** (WiSE 0.75): number/percent clips (23) -19 [-30, -9]; clips whose words all occur in
  non-home training text (79) -14 [-28, -2]; home-only words (22) -4 [-12, +2]; words unseen anywhere (69) -1 [-24, +19].
  Normalised pair: familiar-word clips +1 [-10, +11]; the -14 is on home-only words (-7) and numbers (-5).
- **HW1, date split** (train on 107 home clips from 10-28 and 10-30 x4; 4-seed soup, WiSE 0.75, `hw1/{hm0,hm4}/main`):
  home val = 10-29 + 10-31 (36 clips, days interleaved with training days) +3 [-1, 9]; home test = 11-02..11-04 (48
  clips, later days) +1 [0, 3]. No gain on other days, adjacent or later.
- **Same model, no home data** (`hw1/hm0` soup = 112 in-home errors, as F1): in-home 10.0 %, v34 val 4.2 % / test 5.5 %,
  s3ov val 14.3 % / test 6.9 %, OOV50 3.5 %, s3 test 0.6 %. 69 of 193 in-home clips contain a word absent from all training
  text; in `rc0sp` they carry 104 of 246 errors.
- **Reading**: in-home clips help in-home WER only in the random split, and about half of that is the number/percent
  format; on a date split (new days) they do not help. That points to per-day content and session similarity (topics,
  numbers, same-day recording conditions) more than a stable visual "home" domain. Unseen words remain the largest error
  source, which no extra sentences (real or generated) fix unless the words overlap. Caveat: 2 seeds per arm; per-model seed
  noise on in-home is ~13 errors.
- **Word-level split** (Preyansh: "Yes, split it"; `errbreak/homeshift_words.py`, output
  `/scratch/pa2753/synvid/errbreak/homeshift_words.txt`). Each substitution / deletion is charged to its reference word's
  class in the clip's fold: N numbers / percent (42 words), H only in the fold's home_train (28), C in non-home training
  text (938), U in no training text (108); insertions kept apart. Alignment totals equal the reported edit distances.
  Seed 1 (all 5 folds for every arm), 193 clips, WiSE 0.75:
  `rh4 - rc0` C **-19 [-36, -3]**, N 0, H 0, U -1 [-3, 0], insertions +2 (total -18);
  `rh4sp - rc0sp` C **-24 [-41, -9]**, N -7 [-13, -2], H 0, U 0 [-3, 3], insertions 0 (total -31).
  Seeds 1+7 and WiSE 1.0 agree (C -11 to -38; U -5 to +6, never clear).
- **Reading of the split**: home-only words have 0 errors even without home data, and unseen words (18 % error rate in
  `rc0` vs 9 % on familiar words) do not improve. The gain is on words the model already knows from the read and phone
  clips: home clips teach it to read known words in home recordings. That is a recording-condition / speaking-style
  effect, not vocabulary. (The clip-level line above credits part of the normalised gain to "home-only word" clips; at
  word level those fixes are on the familiar words inside them.) With the date-split null, the effect looks tied to
  same-period recordings; HW1's later-day tests are small (36 / 48 clips, 17-23 errors), so a weak general home effect
  is not ruled out.
- **Composition check (2026-11-25, Preyansh: "what is the composition of the inhome clip test set and werent the real
  clips added from different days or different iphone?")**, from the role files of `semg3_rcv_20261109_v1`, the session
  notes (`semg3/sessions/*/SESSION.md`) and the v3.4 take sidecars:
  - In-home 193 (`dc_home_all`): patient's own iPhone 17 Pro, 1080x1920 30 fps, real use at home (187 Talk "live", 6
    Conversation), 10-28 47 / 10-29 21 / 10-30 62 / 10-31 15 / 11-02 24 / 11-03 14 / 11-04 10, times 09:46-21:56.
  - Base real clips (`real_all` 117, x4 in every recipe): Convey live use on 2026-10-22 11:08-13:06, **iPhone 15 Pro**.
  - v3.4 (`v34`, used by TR97 / TRall and in every HW2 arm): read sentences on 2026-10-28 13:00-13:26, sidecar device
    `iPhone18,1` (iPhone 17 Pro), front camera, portrait 1080x1920 30 fps. **Correction**: the "Facts found while
    planning" note above says v34 is "15 Pro" by folder name; only `real` is 15 Pro. v3.4 matches the home clips' phone
    model and was recorded the same day as the first home clips (home starts 12:53 that day), but as one 26-minute
    session of prompted reading, not live use.
- **Quality by source, in-home added to the 7.6 S2 audit** (Preyansh: "what is the quality of the macbook clips";
  `a24/s2_home.py`, output `a24/audit/s2_home.json`; s3 / s3ov / v34 / real rows re-read from `audit.json`; ffprobe on
  20 files per source; login node, nice 19, ~45 s CPU). Crop metrics as 7.6 (devcrop grey, centre 88; medians):

  | source | n | file | Mbps | mouth px | devcrop scale | contrast | brightness | sharp |
  |---|---|---|---|---|---|---|---|---|
  | s3 MacBook read | 240 | 1920x1080 H.264 Baseline ~30 fps | 9.8 | 137 | 0.32 | 23.3 | 86 | 181 |
  | s3ov MacBook read | 262 | 1920x1080 Baseline / High | 11.3 | 152 | 0.28 | 25.5 | 96 | 226 |
  | v34 iPhone 17 Pro read | 298 | 1080x1920 High 30 fps | 8.5 | 162 | 0.31 | 24.4 | 81 | 191 |
  | real iPhone 15 Pro live | 112 | 1080x1920 High 30 fps | 8.2 | 274 | 0.18 | 31.1 | 85 | 178 |
  | **in-home iPhone 17 Pro live** | 193 | 1080x1920 High 30 fps | 8.3 | **238** | 0.20 | **32.5** | **98** | 188 |

  In-home p10-p90: mouth 200-289 px, contrast 23-44, brightness 80-118, sharp 94-320 (much more spread than the read
  sessions). Reading: the MacBook files are not low quality (1080p, ~10 Mbps, same bitrate class as the phones); what
  differs is capture. The mouth is ~40 % smaller in pixels and crop contrast ~25-30 % lower than at home. The v34 phone
  reading session looks like the MacBook sessions on these numbers, not like home; the live-use clips (real, in-home)
  have the large, high-contrast mouth. Sharpness is not comparable across face sizes (7.6 item 4).
- **How much the non-home real clips matter once home clips are in** (Preyansh: "Is there a ceiling for using synthetic
  videos ..."; Tianyu's HW7 / HX arms vs HW2 `rh4sp`, same folds, seeds 1+7, in-home errors, paired clip bootstrap):
  drop the 502 MacBook read clips (`hw7/rh4sp_nomac`) +21 [-8, 51] at WiSE 0.75, +27 [1, 54] at 1.0 (worse); drop the
  298 v34 phone read clips (`hw7/rh4sp_nov34`) +6 [-21, 33] / +8 [-15, 32]; MacBook clips weighted x2 (`hx/rh4sp_mac2`)
  +2 [-24, 26] / +16 [-6, 38]. Seed 1 alone: +23 / +16 / +15 at 0.75.
- **Ceiling reading**: read-style clips (MacBook, phone reading) are the base the model needs, but the base is saturated:
  more of them (x2 weight, +296 v34 in 7.18, +97..532 generated in 7.14-7.19) adds nothing. Real home clips help only
  when they come from the test clips' own days (HW2 -18 to -46); from other days, adjacent or later, they gave nothing
  (HW1). So even a perfect home-like generator is capped near 0 on new days with the tests we have; on the current
  193-clip random split it is capped by what the real home clips give (-18 to -31 at WiSE 0.75), and reaching that
  would need first frames and text from the test days themselves (leakage for this test).

## 7.22 Meeting with Tianyu, 2026-11-26: five semg3 experiments (written 2026-11-26 before any job; Preyansh: "My order would be error analysis and the stronger benchmark first, then conditioning and downstream mixture experiments")
Owner: session "Synthetic lip-video generation for lip-reading". The "Text-to-video pipeline audit plan" session runs only
V7 on conf40 (recorded under 7.20) and starts none of the items below (split agreed 2026-11-26).

### 7.22.0 Where this starts (records, not recall)
- Goal 2 (generated video lowers WER) closed by 7.19's pre-registered rule: on Tianyu's split T0 soup a0.75 = 117 in-home
  errors, soup + chain = 93 (7.18); +97 / 219 / 532 V4 clips: chain +0 / +9 / +7, soup +3 / +11 / +15 (harm at 532);
  pre-train on synthetic (PS) +1 [-12, 15]. 296 *real* phone clips of new sentences (TRall): chain -3 [-18, 11].
- Generator (goal 1): C4 0.213 heldout30 / 0.218 conf40 (stock USR 2.0, 3 seeds; real 0.231 / 0.158); one-stage
  zero-shot 0.289; two-stage zero-shot 0.440 / 0.469. Generated mouths slower (C4 speed 1.89 vs real 2.41); V7 prompt
  2.38 at 0.237 (7.20; conf40 check running in the other session).
- In-home domain (7.21): home clips help only from the test clips' own days (HW2 random CV -18 to -38); other days
  (HW1) +3 [-1, 9] / +1 [0, 3]. Gain sits on familiar words; unseen words (18 % error vs 9 %) do not move.
- Error buckets on the deployed F1 chain (errbreak/results.md, 81 errors): numbers 10, final word 12, unseen 11, seen-word
  substitution 24, deletion/insertion 24; ~33 errors are not in the 20-best. No in-home sentence repeats a recorded one.

### 7.22.1 Screen against closed items (each meeting idea vs the recorded reason it might already be dead)
| meeting idea | closest closed item | recorded reason | what is new here |
|---|---|---|---|
| (3) ~5,000 conversational sentences | 7.17/7.18 dose ladder (97-532 DailyDialog clips, harm grows with dose); A18 (unseen-word support video, ~4-5 errors reachable); TRall 296 real: no gain | more generated clips of written 3-10-word text make the model worse; vocabulary targeting reaches few errors | 4-10x more unique sentences of *spoken* style, broader vocabulary, at a **fixed** synthetic share; tests diversity, not dose |
| (4) real/synthetic ratio | 7.18 arms had uncontrolled shares 9 / 18 / 35 % of rows (97 / 219 / 532 clips x1 vs 970 real-weighted rows), so share and pool size moved together | harm grows with share | share fixed by a sampler and crossed with pool size (532 vs 2,000) |
| (5) curriculum | 7.19 PS = synthetic first, then real: no change (+1); PM soup -11 not confirmed by chain | synthetic-first adds nothing | the meeting's order is the reverse: real first, synthetic ramped in late |
| (2) in-home first frames | 7.20 V6: iPhone first frames at MacBook face size +0.100 readability (worse); 7.21 HW1: real home clips from other days gave no gain | iPhone frames read worse; other-day home data is ~0 | gate first (readability on 70 sentences); downstream only if it passes; frames strictly from non-test days |
| (1) 60+ sentence benchmark, fine-tuned judge | 7.12 conf40 (40 unused sentences, stock judge only) | none closed; stock judge only | fine-tuned judge that never saw the benchmark sentences; 70 sentences |
| error analysis | errbreak (F1 chain), recur.py, 7.21 word split | done on F1 / HW2, not on T0 (the base of all synvid arms); no frequency, viseme or rare-context view | T0 base, word frequency band, viseme-identical substitutions, clip rare-word density |

Prior written now: every recorded dose/ratio/real-control result is null or harm; P(any D arm "help" at the primary
readout) ~10 %. The plan is staged so the expensive part (5,000 generated clips, ~150-200 GPU-h) runs only after
cheap stages say it can matter.

### 7.22.2 Plan (order = Preyansh's; E and B in parallel first)
| # | item | what it tests | cost | read-out / rule (frozen now) |
|---|---|---|---|---|
| E | **Error analysis on the T0 base** (`errbreak/e22.py`, CPU) | Where T0 soup a0.75 (117) and soup + chain (93) errors fall: per reference word (Levenshtein alignment) - number/percent; seen / unseen in T training text (s3 + s3ov + real); general-English frequency band (wordfreq Zipf >= 6, 5-6, 4-5, 3-4, < 3); function vs content word (fixed stop-list); final word; **viseme-identical substitution** (ref and hyp words share a viseme sequence via CMUdict + Lee-Keating classes = the homophone ceiling no video fixes). Per clip: rare-word density (content words Zipf < 4), length, day, Spearman vs clip WER. Ref vs hyp text listing sorted by class written **on the cluster only** (`/scratch/pa2753/synvid/a22e/listing.txt`) for Preyansh / Tianyu to read; counts only in the repo. | ~1 h CPU | Error rate per class with clip-bootstrap CI. Corpus rule for X (fixed now): if unseen + Zipf < 4 content words carry >= 40 % of chain errors -> X selects for vocabulary breadth (greedy new content-word types, Zipf 3-5); if viseme-identical substitutions carry >= 30 % -> report that video cannot reach them and ask before X; else X = random natural sample of spoken utterances. No test word, n-gram or topic list enters any X filter; only these aggregate shares. |
| B | **Stronger benchmark: B70 = heldout30 + conf40, two judges** | Judge **J** = Tianyu recipe (a25_t, seeds 1/3/7/42, soup + WiSE 0.75) with every training row whose normalised text is a B70 sentence removed (count reported), so J has never seen the benchmark sentences; J sanity = in-home / test53 within noise of T0. Score every clip with stock USR 2.0 (beam 40, as 7.8) and J (beam 10, CTC 0.1). Recipes, 3 seeds each: real; two-stage zero-shot (exists both sets); one-stage zero-shot K1a (heldout30 exists, **conf40 x3 new**); C4 (exists both); V4 (heldout30 exists, **conf40 x3 new**; the generator of every 7.17-7.19 training set); V7 (heldout30 exists, conf40 from the other session). | J ~2.5 GPU-h; 6 conf40 gates ~8-20 GPU-h; judging ~2 GPU-h | Per recipe: mean per-clip WER (capped 1) and corpus WER under each judge; real - recipe gap under J (the meeting's ~7 % vs ~20 %). Pairwise: per-sentence 3-seed means, paired bootstrap over sentences (10k); "better" = CI upper < 0. Reported for B70 and conf40 alone (heldout30 selected C4/V4/V7). Judge agreement: Spearman over clips. **Generator for X and C** = lowest J mean on B70; if its CI vs the runner-up includes 0, the one with higher ApNet speed; default C4. |
| C1 | **In-home first-frame gate** | Day folds fixed now: F1 = {10-28, 10-29, 11-02} (92 test clips), F2 = {10-30, 10-31, 11-03, 11-04} (101). Frame pool per fold = frame 0 of in-home clips from that fold's days (test clips allowed as frame sources for the *other* fold only, per the meeting rule) plus the non-test package videos (`semg3-talk-labeled-20261107`, 36 outside the 193; days read from sidecars). Square centred on the mouth, face scaled to the MacBook ratio (V6 rule, K = 2.265). B70 sentences, B's generator, 3 seeds, frames drawn `random.Random(20261226)` from both folds. | ~5-15 GPU-h | Paired vs the same recipe with MacBook frames on B70 (J judge, sentence bootstrap). **Pass** = home - MacBook point estimate <= +0.03 and CI upper < +0.10. Fail -> C2 not run (V6 precedent). |
| X | **Conversational corpus** (`a22x/x_prep.py`, CPU) | Sources (download needs Preyansh's OK; licences checked before use): Santa Barbara Corpus of Spoken American English (CC BY-ND 3.0, face-to-face talk) + Taskmaster-1 spoken two-person dialogues (CC BY 4.0, everyday tasks). Utterances 3-12 words, disfluencies / partial words / overlaps removed, numbers written as words (target style), A18 leak rule against every eval transcript incl. the 193 in-home clips. 5,000 drawn by `random.Random(20261227)` (or the E breadth rule), stored in random order so any prefix is a random subset. Descriptive only after freezing: type coverage vs DailyDialog S570. | ~2 h CPU | Frozen text file + sha256 before any generation. |
| G | **Generate X**, stage 1 = X[:2000] | B's generator, MacBook s3 frames (G5 rule, new seeded templates `random.Random(20261228)`), seed 1, whisper check + seed-2 retry, devcrop, `a21_post.py`. Placement: Torch preemptible a100/h100/h200 + BigPurple a100 (generation inputs only, as 7.14 placement). | ~60-80 GPU-h (one-stage ~1.8 min/clip on H200) | Counts dropped reported, not replaced. |
| D | **Ratio x diversity x curriculum on Tianyu's split** (`a25_t` + a share sampler: each batch draws a fraction s of rows from the synthetic pool, without replacement per pass; real rows keep t_real_all x4 weighting; 1,000 updates as T0) | `D30-532` s = 0.30, pool X[:532] (diversity control, same generator); `D30-2k` s = 0.30, X[:2000] (**primary**, the meeting's 70/30); `D10-2k` s = 0.10; `DC-2k` real only for updates 1-500, s ramps 0 -> 0.30 over 501-1000. Seeds 1/3/7/42, soup + WiSE 0.75, chain. | 16 trainings + 4 soups ~10 GPU-h | vs T0 with the 7.18 readouts; **primary = D30-2k - T0, soup a0.75 + chain**; help = CI upper < 0, harm = CI lower > 0. Diversity effect = D30-2k - D30-532 (descriptive). **Stage 2** (generate X[2000:5000], ~100 GPU-h, then D30-5k / D10-5k / DC-5k) only if D30-2k - D30-532 soup a0.75 <= -5 or any 2k arm reads help; otherwise stop and report. |
| C2 | **In-home-frame arm** (only if C1 passes) | Per fold f: X[:532] regenerated with fold-f frames; train T + S_f at s = 0.30 (4 seeds, soup); score on the *other* fold's clips only; folds summed = 193 clips. | ~35 GPU-h gen + 8 trainings | **C2 - D30-532** on the same clips (frame source only), soup + chain primary; same help / harm rule. |
| L | **Literature: real/synthetic ratio and curriculum** (0 GPU, while Torch is unreachable) | Adds to 4.2 / 5.3 (synthetic video for VSR already reviewed): published mixing ratios, sampling schedules and curricula for synthetic training data in ASR (TTS) and VSR. | 0 GPU | Bullet list with paper IDs and numbers checked in the text; used only to set D's shares if it gives a reason to change them before D starts. |

Total if every stage runs: ~140-250 GPU-h; stage 1 path (E, B, C1, X, G 2k, D) ~90-120 GPU-h.
Data rules: no test-day text or vocabulary in any generated sentence (A18 leak rule); in-home frames only from days
outside the scored fold; patient video stays on Torch except generation inputs on BigPurple; nothing uploaded elsewhere.
Not in this plan: the meeting's deepfake demo (not committed); LTX fine-tuning beyond the existing S8b LoRA (A21 step 6 and the 12-gate sweep).

### 7.22.3 L result: literature on mixing ratio and curriculum (2026-11-26, numbers read in the full texts)
- **AudioVSR, Yang et al., EMNLP 2024 (2024.emnlp-main.858)**: real share beta controlled by repeating real data;
  Wav2Lip (audio-driven) clips, LRS3. Fitted optimum beta ~0.5 (50 % synthetic) in zero-shot and full-shot (Fig. 3);
  full-shot 433 h real 28.6 -> 433 h real + 433 h synthetic 26.0, synthetic only 32.1 (Tab. 4); 30 h real 43.3 -> + 29 h
  synthetic 40.8 (Tab. 1). Many speakers, weak baselines, audio-driven: does not transfer directly to one patient with
  a strong fine-tuned model.
- **Huang et al. 2305.16333 (TTS for ASR, Meta)**: "mixing ratio" = how often synthetic data is seen vs other data,
  tuned per set: up to 50 % synthetic fine for LibriSpeech, **<= 10 % best for the in-house sets** (Sec. 4.1). Text
  augmentation helped only where the seed corpus was large and diverse (Sec. 4.2.2). Supports testing 10 % next to 30 %.
- **Synt++, Hu et al. (Apple) 2110.11479**: naive real + synthetic *hurts* the larger model (LibriSpeech 960 h, 116M:
  test-clean 2.9 -> 3.0, test-other 6.9 -> 7.4; Tab. 1), like our 7.18 harm. Two fixes: rejection sampling with a
  real/synthetic discriminator, and **double batch-norm statistics** (mini-batches all real or all synthetic, two sets of
  BN running stats, only the real ones used at test). Ablation (Tab. 3, 116M): naive 3.0 / 7.4; + rejection 2.8 / 7.0;
  + double BN 2.7 / 6.7; both 2.6 / 6.5.
- **Curriculum**: no paper found that tests "real first, synthetic ramped in later"; closest is oversampling real data in
  later sub-epochs (2407.17997). DC-2k stays exploratory.
- **What it changes in D (amendment, before any D job)**: add arm `D30-2k-dbn` = D30-2k with pure mini-batches (30 % of
  updates all-synthetic, 70 % all-real) and separate BN running statistics in the visual front-end, real statistics at
  test (only if USR 2.0's front-end has BatchNorm; checked in the code before the run, else dropped and recorded).
  The whisper check + devcrop filter stays our rejection step; a judge-J readability filter is not added (one change
  at a time). D is now 5 arms (~12 GPU-h).

### 7.22.4 Launch log and amendments (2026-11-26, before any result)
- **Peer split confirmed**: the "Text-to-video pipeline audit plan" session runs V7 on conf40 (jobs 24715891-3, recorded
  under 7.20); B reads those clips read-only when done. It hands the in-home first-frame item to this session and notes 36
  in-home package videos (`semg3-talk-labeled-20261107`, 229 videos) are outside the 193 test clips.
- **J contamination check** (`a22/code/j_prep.py`, `a22/splitJ/prep.json`): **57 of the 70 B70 sentences are in T0's
  training roles** (t_s3_train 28 rows, t_s3ov_train 28, t_real_all 1); the other 13 are v34 sentences, not in T. So T0
  cannot be the fine-tuned judge; J drops those 57 rows (240/262/112 -> 212/234/111). b70 sha256 b5c39441...
- **Trainer facts that change D** (read in `v1/code/usr2_ft_v1.py`): one clip per forward, accum 4, so 1,000 updates =
  4,000 clip samples; real T rows (240 + 262 + 112 x4 = 950) are seen ~4.2 times. At share s = 0.30 a run sees ~1,200
  synthetic samples, at 0.10 ~400. A pool larger than ~1,200 is never fully seen at 1,000 updates, so 2,000 or 5,000
  clips cannot test diversity at T0's budget. **Amendment**: stage 1 = X[:1200] (each clip seen ~once at 0.30), arms
  D30-532 (each seen ~2.3x) vs **D30-1.2k (primary)**, D10-1.2k, DC-1.2k, D30-1.2k-dbn. Stage 2 (X up to 5,000) only
  with a longer schedule (3,000 updates, s = 0.30 -> ~3,600 synthetic samples) and its own real-only 3,000-update control;
  trigger unchanged (D30-1.2k - D30-532 soup a0.75 <= -5 or any arm "help"). Generation stage 1 ~40-50 GPU-h.
- **Double BN, how**: the front-end has BatchNorm (the WiSE code skips `num_batches_tracked`). With one clip per forward,
  batch statistics are per clip in both domains; only the running statistics used at test mix domains. `dbn` = BN
  momentum 0 on synthetic forwards (running stats updated by real clips only), i.e. Synt++'s "real statistics at test".
- **Jobs (Torch, account torch_pr_39_general, preemptible a100/h100/h200)**: E `a22_e` 24717327; conf40 gates
  K1a s1/3/5 24717481/84/86, V4 s1/3/5 24717483/85/87 (`a24/conf/{k1a,v4}_s*`); J seeds 1/3/7/42 24717596/98/99/601,
  soup 24717603; J judging + collector `a22_bJ` 24717991 (after the soup). **BigPurple twins** for J (a100_short; split
  roles = a strict subset of the already-mirrored a25 roles, no new data moved): 30225235-38, soup 30225239. First J soup
  to finish is used; the other copy is cancelled; a BigPurple J checkpoint is copied to Torch, where all clips are judged.
- **Launch log 2 (2026-11-26 06:10-06:30)**: Torch J twins cancelled (BigPurple J started first: 30225235-38 running,
  soup 30225239); J judging is resubmitted on Torch once the J checkpoint is copied there. **C1 items** (`a22/code/c1_items.py`,
  CPU job 24718189, `a22/c1/prep.json`): 70 in-home templates (dates 10-28 13, 10-29 9, 10-30 26, 10-31 6, 11-02 9, 11-03 5,
  11-04 2), K_mac 2.255; **every in-home crop is clamped at the full 1080 width and the face is still 1.43x the MacBook
  size (median; 1.10-1.96)** - home clips are filmed closer than any read session, so C1 tests the home framing as
  recorded (V6 matched the face size and was worse). C1 gates = C4 settings, Torch only (in-home frames are not moved to
  BigPurple): heldout30 `a22/c1/h_s{1,3,5}` 24718525-27, conf40 `a22/c1/c_s{1,3,5}` 24718528-30. **Amendment**: C1 uses
  C4 rather than waiting for B's pick, so it pairs with the existing C4 runs on the same sentences (frame source is the
  only change); `b22.py` reads it as recipe `c4home`; C1 pass rule unchanged (pair = c4home - c4 under J).
  conf40 K1a / V4 **BigPurple generation twins** (items `items/conf` = the 40 MacBook first frames, LoRA already there):
  30225292-97 into `a22/conf/{k1a,v4}_s*`; raw clips are pulled into the Torch dirs `a24/conf/{k1a,v4}_s*` and the Torch
  gate job resumes from them (whisper check, devcrop, judge); whichever copy starts first runs, the other is cancelled.

### 7.22.5 E result: where T0's in-home errors are (2026-11-26, job 24717327, `a22/code/e22.py` -> `/scratch/pa2753/synvid/a22/e/e22.json`; ref/hyp listing cluster-only `a22/e/listing.txt`)
Chain re-run reproduces 7.18 exactly (plain 117, chain 93 / 1,116 words). Frequency = counts in the DailyDialog pool
(314k tokens; wordfreq is not installed, so bands are coarse: "Zipf" from a small conversational corpus). CMUdict 123k words.

| class (ref word) | words | plain err (rate) | **chain err (rate) [95 % CI]** | share of 93 |
|---|---|---|---|---|
| N number / percent | 49 | 10 (20 %) | 10 (20 %) [11, 30] | 11 % |
| U unseen in T training text | 180 | 27 (15 %) | 23 (13 %) [8, 18] | 25 % |
| seen, very common (Zipf >= 6) | 721 | 49 (7 %) | 43 (6 %) [4, 9] | 46 % |
| seen, Zipf 5-6 | 128 | 13 (10 %) | 3 (2 %) [0, 5] | 3 % |
| seen, Zipf < 5 (incl. absent from DailyDialog) | 38 | 3 | 3 | 3 % |
| insertions | - | 15 | 11 | 12 % |

- Ops (chain): 54 substitutions, 28 deletions, 11 insertions; **deletions + insertions = 39 of 93 (42 %)**.
- Function words 38 errors (5.9 %), content words 44 (9.3 %); final word 9.8 % vs 6.8 % elsewhere.
- **Viseme-identical substitutions: 1 of 93 on the chain (5 of 117 plain).** Single-word homophones are not the limit;
  the "ambiguity ceiling" is not close (multi-word re-segmentations are not counted by this measure).
- Rare-context clips: Spearman(rare-word density, clip errors/word) = 0.10 chain (0.18 plain): clips about
  specialised topics are only slightly worse.
- By day (chain errors / words): 10-28 21/280 (7.5 %), **10-29 21/118 (17.8 %)**, 10-30 33/338 (9.8 %), 10-31 3/79,
  11-02 9/154, 11-03 3/89, 11-04 3/58 (later days 3-6 %).
- **Corpus rule (frozen) -> random natural sample**: rare/unseen content words carry 25.8 % of chain errors (< 40 %),
  viseme-identical 1 % (< 30 %). So X is a random sample of spoken utterances, no vocabulary-breadth selection.
- Reading vs the meeting hypothesis ("most in-home errors are uncommon / unseen words"): unseen words do fail twice as
  often (13 % vs 6 %), but they are a quarter of the errors. Almost half are on very common words, and 42 % are
  deletions / insertions (words dropped or added, often at the end). A corpus that only adds vocabulary could reach at
  most ~25 % of errors (and A18 showed ~4-5 of 11 reachable even with real video); length / segmentation errors on common
  words are the larger target, which favours natural spoken utterances (varied length, function-word-heavy) over word lists.

### 7.22.6 X frozen (2026-11-26 06:40-07:00; Preyansh: "Yes, download")
- Downloaded on Torch into empty dirs `a22/x/raw/{sbcsae,taskmaster1}`: `SBCorpus.zip` (UCSB, 1,259,636 B, sha256
  1c8eab15..., 60 TRN transcripts, CC BY-ND 3.0 US) and Taskmaster-1 `woz-dialogs.json` (GitHub google-research-datasets,
  37,204,053 B, sha256 cd3bc4e9..., CC BY 4.0). Text only, no audio.
- `a22/code/x_prep.py` (CPU jobs 24719600 -> 24719655; three cleaning fixes after reading samples of the *public* text:
  overlap brackets inside words, `[XX]` / `(Hx)` markup, accented letters, repeated-word disfluency, spelled-out names):
  SBCSAE 70,083 intonation units -> 42,130 sentences -> 16,133 kept (7,016 dropped for unintelligible / truncation
  markers, 18,981 for length) -> 15,475 unique after the leak rule; TM1 user turns -> 37,357 kept -> 25,584 unique.
  Leak rule removed 27 + 37 exact matches with patient role / pool text.
- **X = `a22/x/x5000.jsonl`, 5,000 sentences, sha256 883e67ab5f5192829494f681a0a56ea236d451789d360c0550a323d3a0610f75**
  (read-only), 2,500 per source, interleaved; X[:532] = 267 SBCSAE + 265 TM1, X[:1200] = 588 + 612. Lengths 3-12 words
  (3: 655 ... 12: 225, median 6); 3,595 word types. Corpus rule from E: random natural sample (no breadth selection).
- **D trainer ready (2026-11-26 07:20)**: `a22/code/patch_d.py` -> `v1/code/usr2_ft_d.py` (md5 7b221c99...; source md5
  checked). Smoke job 24719725 (40 updates, share 0.5 from update 10, dbn, v4s570 pool): syn_seen 20 at step 20 and 59
  at step 40 (expected ~20 / ~60), 40 BatchNorm modules under dbn, val WER 9.9 -> 8.7 %. `a22/code/d_t.sbatch` = a25_t with
  the D flags (runs land in `a25/runs/<ARM>` so `a25_score.py` / `a25_chain.sbatch` read them unchanged).
- **G items ready**: `a22/code/x_items.py 0 1200 100` (CPU 24719721) -> `a22/x/items_0_c00..c11`, 100 items each, dose
  prompt / length / MacBook-template rule, templates `random.Random(20261229)`. Generation starts when B names the generator.
- conf40 s5: BigPurple twins 30225296/97 started first (07:16) -> Torch 24717486/87 cancelled; Torch gate resumes after the pull, as s1/s3.
- **G chain ready**: `a22/code/g_submit.sh` (GEN=c4|v4|v7|k1a; dose_submit pattern: 12 gate.sbatch NOSCORE chunks ->
  a21_post.py train `xg_<GEN>_c<k>` -> `g_merge.py` -> `a25/man/x532_<GEN>.jsonl` (rows in X[:532]) and
  `x1200_<GEN>.jsonl` (rows in X[:1200])). V7 items made by `s5_items.py artic` per chunk. Submitted once B names GEN.
- **J ready (BigPurple 30225239, 07:20)**: soup of seeds 1/3/7/42 (B70 sentences removed from training), WiSE 0.75:
  in-home 114 / 1,116 word errors (10.2 %; T0 117), a1.0 117. On par with T0, so J is a usable judge. md5 cb98c370...;
  copied to Torch `a22/runs/J/soup/wise_a0.75.pth` for `b22_judge.sbatch`.
- B judge J submitted on Torch 24724573 (pr_39, LevelFS 0.26 vs pr_60 0.12); rerun as conf40 K1a/V4/V7 and C1 runs complete.
- **B validity rule (set 08:40, before any J score of C1)**: C1 h_s3 has 4/29 devcrop-invalid clips (> 5 % missing frames;
  MacBook C4 0/87). judge.py scores every row, as in the A24 gates (readability on all clips, validity a separate check), so
  B primary = all clips; `b22.py` now resolves runs by judge lines == rows (was == valid rows, which skipped C1 h_s3) and
  adds `J_valid` (J on valid clips only, secondary) and validity per recipe. C1 read: pass rule on all clips; the valid-only
  diff and the validity rate are reported next to it (D/C2 training drops invalid clips via a21_post, so validity = yield).

### 7.22.7 B result, partial (2026-11-26 08:44, job 24724573; `a22/b/b22.json`)
Complete so far: heldout30 all recipes x 3 seeds; conf40 only zs2 / c4 / real (K1a, V4, V7 conf40 still generating on
BigPurple; C1 2 of 6 runs, stock judge only). Mean per-clip WER (cap 1), 3-seed sentence means:

| recipe | stock h30 | J h30 | J c40 | J B70 | J - real (B70 or h30) |
|---|---|---|---|---|---|
| real | 0.231 | **0.073** | 0.082 | 0.078 | - |
| zs2 (two-stage zero-shot) | 0.434 | 0.423 | 0.415 | 0.418 | +0.341 [+0.281, +0.399] |
| k1a (one-stage zero-shot) | 0.289 | 0.266 | - | - | +0.198 [+0.118, +0.280] |
| c4 | 0.213 | 0.193 | 0.217 | 0.207 | +0.131 [+0.091, +0.173] |
| v4 | 0.204 | **0.181** | - | - | +0.113 [+0.066, +0.172] |
| v7 | 0.237 | 0.195 | - | - | +0.127 [+0.068, +0.189] |

- **The two judges disagree about real clips, not about generators.** Stock USR reads the real heldout clips *worse*
  than C4/V4 clips (0.231 vs 0.213 / 0.204; v4 - real -0.028 under stock); J (patient-tuned, B70 sentences held out)
  reads real at 0.073 and every generator 0.11-0.34 worse. So the stock benchmark's "synthetic is as readable as real"
  was the stock model's weakness on the patient, not synthetic quality; under a reader that knows the patient the gap to
  real is +0.11 to +0.13 for the best recipes. Generator ranking is the same under both (Spearman stock vs J cells 0.715).
- **Generators (h30 only so far)**: v4 0.181 < c4 0.193 < v7 0.195 < k1a 0.266 < zs2 0.423. v4 - c4 -0.011
  [-0.074, +0.055], v7 - c4 +0.003 [-0.055, +0.064]: LoRA recipes indistinguishable; LoRA beats zero-shot (c4 - k1a
  -0.073 [-0.163, +0.016]; v4 - k1a -0.084 [-0.153, -0.019]). Pick waits for conf40 (n = 70).
- **C1 early sign (stock, 2 seeds h30, not the pass rule yet)**: c4home - c4 +0.248 [+0.149, +0.346]; c4home stock mean
  0.462 (zero-shot two-stage level); validity 49/58 (MacBook C4 207/207). J read pending (all 6 C1 runs, then b22 rerun).
- conf40 k1a_s1: BigPurple 30225292 done (40 clips, 2 h 37) -> pulled, Torch scoring 24729574 (`a22/code/conf_resume.sh`). First try built the sbatch line through eval and split on ';' / '|' -> sbatch waited on stdin, killed, nothing submitted.
- conf40 v4_s1: BigPurple 30225293 done (40 clips) -> pulled, Torch scoring 24729596. Remaining k1a/v4 s3/s5 pulled + resubmitted automatically by a laptop loop on completion.
- C1 all 6 runs complete 08:58 (h_s1 after one preemption); B judge rerun 24730097 for the C1 J read. conf40 k1a_s3 pulled -> Torch 24730046.
- V7 conf40 done by the audit session (PLAN 7.20b, runs `a24/conf/v7_s{1,3,5}_pre`); `b22.py` resolve() now also checks the `_pre` twin. J on V7 conf40 in the next b22 rerun (24730097 listed before they finished).

### 7.22.8 C1 result: in-home first frames fail (2026-11-26 09:12, job 24730097, `a22/b/b22.json`)
C4 settings, B70 sentences, 3 seeds, first frame = frame 0 of an in-home clip (face as recorded, 1.43x the MacBook size,
crop clamped), vs the same C4 runs with MacBook frames. Judge J (B70 held out of its training), sentence bootstrap:

| | n | c4home J | c4 J | c4home - c4 | rule |
|---|---|---|---|---|---|
| **all clips (primary)** | 69 | 0.368 | 0.207 | **+0.161 [+0.090, +0.235]** | pass needs <= +0.03 and CI upper < +0.10 -> **FAIL** |
| devcrop-valid clips only | 63 | 0.303 | 0.207 | +0.096 [+0.032, +0.164] | also fails |
| stock judge, all clips | 69 | - | - | (h30 2 seeds earlier: +0.248) | - |

- In-home frames make clips about as hard to read as the two-stage zero-shot generator (c4home - zs2 -0.047
  [-0.118, +0.025]) and 0.29 worse than real. Validity 175/207 (85 %) vs 207/207 for MacBook frames: 1 in 7 in-home
  clips loses the face/mouth crop for > 5 % of frames, so the yield cost adds to the readability cost.
- Same direction as V6 (A24: face-size-matched in-home-like frames were worse). The meeting idea "condition on in-home
  images" does not survive the first gate with the current LoRA (trained on iPhone read speech) and one-stage pipeline.
- **Consequence (frozen rule)**: C2 (in-home-frame training arm) is not run. D proceeds with MacBook first frames.
- conf40 K1a / V4 all 3 seeds generated on BigPurple, pulled, Torch scoring 24729574/96, 24730046, 24730940, 24732806/26. Final B judge pass 24732829 (afterany the two s5 scorings) -> generator pick.

### 7.22.9 B final and generator pick (2026-11-26 10:39, job 24732829, 38 runs; `a22/b/b22.json`)
All recipes x 3 seeds on B70 (heldout30 + conf40; one heldout sentence missing in every generated recipe, n = 69).
Mean per-clip WER (cap 1), 3-seed sentence means; validity = devcrop-valid clips:

| recipe | stock B70 | **J B70** | J - real | J vs C4 | validity |
|---|---|---|---|---|---|
| real | 0.189 | **0.078** | - | - | 70/70 |
| zs2 (two-stage zero-shot) | 0.454 | 0.418 | +0.341 [+0.282, +0.399] | +0.208 | 208/208 |
| k1a (one-stage zero-shot) | 0.331 | 0.270 | +0.193 [+0.138, +0.252] | +0.063 [+0.012, +0.114] | 207/207 |
| c4 (iPhone LoRA) | 0.216 | 0.207 | +0.131 [+0.089, +0.175] | - | 207/207 |
| v4 (c4 + video CFG 4) | 0.213 | 0.168 | +0.092 [+0.052, +0.136] | -0.038 [-0.079, +0.002] | 207/207 |
| **v7 (c4 + articulation prompt)** | 0.212 | **0.165** | +0.089 [+0.052, +0.126] | **-0.042 [-0.076, -0.006]** | 207/207 |
| c4home (C1) | 0.448 | 0.368 | +0.292 [+0.227, +0.357] | +0.161 [+0.090, +0.235] | 175/207 |

- **Pick (frozen rule)**: lowest J mean = V7 0.165; V7 - V4 (runner-up) -0.004 [-0.042, +0.035] includes 0 -> higher
  ApNet mouth speed on B70: V7 2.44 (h30 2.38, c40 2.49) vs V4 1.92 (1.95 / 1.90); C4 1.88; real 2.34 (h30 2.41, c40 2.29) -> **GEN = V7**.
- The stock judge cannot separate C4 / V4 / V7 (all within 0.004) and puts them level with real; J separates them and
  keeps every generator >= 0.09 behind real. Stock vs J cell Spearman 0.72. Under J the zero-shot one-stage pipeline is
  clearly worse than any LoRA recipe, and the gap to real for the best recipe (+0.09) is the number D has to overcome.

### 7.22.10 G and D launched (2026-11-26 10:45, Torch pr_39, LevelFS 0.24 vs pr_60 0.13)
- **G**: `GEN=v7 a22/code/g_submit.sh` -> V7 items `a22/x/items_0_c<k>_v7` (s5_items artic on the frozen X items), 12 chunks
  x 100: gen 24738342/47/54/58/60/62/66/68/70/72/75/78, per-chunk manifests (whisper label check + devcrop) 24738343..79,
  merge 24738380 -> `a25/man/x532_v7.jsonl`, `a25/man/x1200_v7.jsonl`.
- **D** (`a22/code/d_submit.sh`, all afterok the merge): D30_532 24738429-32 soup 24738433; **D30_1k2** 24738434-37 soup
  24738438; D10_1k2 24738439-42 soup 24738443; DC_1k2 (START 500, ramp) 24738444-47 soup 24738448; D30_1k2_dbn 24738449-52
  soup 24738453; chain 24738454 -> `a25/chain_a25_d22.json`. Readout: `a25_score.py` arms vs T0 (output copied so the
  A25 score.json is not overwritten), primary D30_1k2 - T0 soup a0.75 + chain; stage-2 trigger as 7.22.4.
- **G done 16:41** (12 chunks, 17 min - 4 h each on H100/H200): 1,051 / 1,200 X sentences kept (87.6 %; every drop is
  the whisper label check after the gate's retries, devcrop dropped none). Pools: `x532_v7` 468 rows (SBCSAE 236 / TM1
  232), `x1200_v7` 1,051 rows (517 / 534). D trainings released.

### 7.22.11 D result: no mixture helps; stage 2 not triggered (2026-11-26 20:10, job 24787469, `a22/d/score_T0.json`, `score_D30_532.json`)
Tianyu v1.8 split / recipe, 1,000 updates, seeds 1/3/7/42, soup + WiSE 0.75, Qwen chain; V7 synthetic pools (MacBook
first frames, X conversational text). All 20 trainings saw the planned synthetic count (30 %: 1,140-1,233; 10 %: 377-409;
DC ramp: 291-305). Reproduction gate: T0 soup a0.75 in-home 117 (F1 112 +- 12) PASS. In-home word errors (1,116 words),
arm - T0, paired clip bootstrap:

| arm | soup a0.75 | **soup a0.75 + chain (primary)** | 4 seeds a0.75 | soup a1.0 |
|---|---|---|---|---|
| T0 | 117 | 93 | 488 | 121 |
| D30_532 (30 %, 468 sentences) | +19 [+3, +36] harm | +9 [-2, +22] | +52 [+3, +105] harm | +10 [-6, +27] |
| **D30_1k2** (30 %, 1,051 sentences) | +17 [+3, +33] harm | **+4 [-7, +15] no change** | +62 [+20, +108] harm | +8 [-12, +27] |
| D10_1k2 (10 %) | +3 [-9, +14] | +4 [-7, +17] | +19 [-22, +62] | +7 [-8, +21] |
| DC_1k2 (real first, ramp to 30 %) | +9 [+1, +20] harm | +8 [-3, +22] | +16 [-11, +46] | -2 [-13, +6] |
| D30_1k2_dbn (BN stats real only) | +16 [+3, +32] harm | +18 [+4, +35] harm | +52 [+11, +96] harm | +6 [-12, +24] |

- **Primary: D30_1k2 - T0 = +4 [-7, +15], no change.** No arm reads "help" on any role (read-speech roles s3_oov,
  s3ov_test, s3_test, v34_test all within +-5, no change; t_val65 -1 to -3, no change).
- **Ratio**: 30 % synthetic costs ~+17 in-home errors before the re-rank (+15 %); 10 % is neutral. The re-ranker absorbs
  most of the 30 % cost, which is why the primary reads no change rather than harm.
- **Diversity**: D30_1k2 - D30_532 soup a0.75 -2 [-11, +8], chain -5 [-17, +5]. Twice the sentences (conversational, not
  test-derived) changes nothing. **Stage-2 trigger (<= -5 soup a0.75, or any arm help) not met -> X[1200:5000] not
  generated; D stops here (frozen 7.22.4).**
- **Curriculum** (real only for 500 updates, then ramp): ~half the synthetic exposure and still no gain (+9 harm plain,
  +8 chain). **Double BN** (Synt++ real-statistics idea): no help, worse under the chain (+18 harm).
- Read with B: the best generator is still +0.09 J WER behind real clips of the same sentences. In-home first frames
  (C1) were worse still. Synthetic clips at this quality, in any share / pool size / schedule tried, do not move
  the deployed in-home system; E said the in-home errors are mostly common words and segmentation (not unseen
  vocabulary), which a larger text pool cannot target.

### 7.22.12 Where the meeting list stands (2026-11-26)
| meeting item | result |
|---|---|
| Error analysis before choosing the corpus | E (7.22.5): unseen words 25 % of chain errors, very common words 46 %, deletions + insertions 42 %; corpus rule -> random natural sample |
| 1. Stronger benchmark (>= 60 sentences, zero-shot + fine-tuned judge) | B (7.22.9): B70 x 3 seeds x 7 recipes, stock + J; V7 picked; stock judge hides a +0.09 gap to real |
| 2. In-home conditioning (other-day frames) | C1 (7.22.8): fails, +0.161 [+0.090, +0.235] J WER vs MacBook frames, 15 % crop loss; C2 not run |
| 3. Larger conversational corpus (~5,000, not test-derived) | X frozen (5,000; SBCSAE + Taskmaster-1, leak rule); 1,200 generated; no diversity effect -> rest not generated |
| 4. Real / synthetic ratio | D: 10 % neutral, 30 % harms before re-rank, no change after |
| 5. Curriculum | D: DC_1k2 no gain |
Tianyu's hypothesis that same-day gains come from shared topic / vocabulary: E found unseen-vocabulary errors are a
minority; D's not-test-derived conversational pool gives no gain at any share. Nothing here supports another
synthetic-video round without a generator that closes the gap to real under a patient-tuned judge.
- **Review corrections (2026-11-27, adversarial review of a22 code + 7.22 claims; trainer patch, leak / meeting rules and
  scoring statistics found sound)**: (1) 7.22.9 real ApNet speed corrected to the B70 pool 2.34 (was the conf40-only
  2.29); pick unchanged. (2) **Decode deviation**: 7.22.2 froze J at beam 10 / CTC 0.1, but `b22_judge.sbatch` ran
  judge.py at its default beam 40 / CTC 0.1 (the stock judge's decode) for every recipe. Same decode for all recipes,
  so rankings, pairwise CIs, the V7 pick and the C1 fail stand; the absolute J WERs in 7.22.7-7.22.9 are beam-40 numbers
  and not comparable with J's beam-10 in-home readout (114 / 1,116).

### 7.22.13 Literature: when synthetic video helps a downstream model (2026-11-28; meeting action item)
`docs/investigations/lit-review-synvid-downstream-2026-11-28.md` (3 search angles + verifier, 15 sources re-opened, two
re-checked by hand). In the regime of 7.22 (strong in-distribution reader fine-tuned on the target, synthetic still
behind real) every analogue is null or small: dysarthric Whisper-large-v3 8.05 -> 7.47 dev WER with stroke worse
(2505.12991, dev-selected), TORGO hybrid no better than real (2606.19823), driving gain shrinks from 0.21 to 0.05 m L2 as
real data grows 8k -> 28k (2503.18108), generated-video pretraining turns negative at K=16 on UCF-101 (2505.19495); TTS-only
ASR stays 1.46x real WER even at 2,500 h (2410.12279). Video-only VSR gains from synthetic lip video exist only on weak
multi-speaker baselines (SynthVSR, AudioVSR). Usable leads, none with a strong prior: judge generators by train-on-synthetic /
test-on-real rather than a stock reader (FID tracks utility at r 0.16, 1905.10887); keep a medium band of a real-vs-synthetic
score rather than the easiest clips (2306.00998); lip-reader loss in the generator closes readability (TalkLip 23.43 vs real
23.82 WER on LRS2) but was never tested as recognizer training data. No new experiment proposed from this alone.

### 7.22.14 Is the day effect vocabulary? (2026-11-28, 0 GPU; Preyansh: "the other days have different words than the test day ... if we can generate a lot of synthetic data then we should be able to generalize to a day")
`a22/code/vocab_check.py` (CPU job, `a22/e/vocab_check.json`), T0 soup a0.75 + chain (93 errors), U = word absent from the
T training text (t_s3_train + t_s3ov_train + t_real_all):

| day | clips | WER | U share of words | errors on U words | error rate on seen words |
|---|---|---|---|---|---|
| 10-28 | 47 | 7.5 % | 15 % | 4 / 43 | 4.8 % |
| **10-29** | 21 | **17.8 %** | 14 % | 6 / 17 | **14.3 %** (14 / 98) |
| 10-30 | 62 | 9.8 % | 18 % | 10 / 61 | 7.2 % |
| 10-31 | 15 | 3.8 % | 18 % | 1 / 14 | 0.0 % |
| 11-02 | 24 | 5.8 % | 14 % | 1 / 22 | 3.1 % |
| 11-03 | 14 | 3.4 % | 18 % | 1 / 16 | 1.5 % |
| 11-04 | 10 | 5.2 % | 12 % | 0 / 7 | 0.0 % |

- **The day effect is not vocabulary**: the share of unseen words is flat across days (12-18 %), while the error rate on
  words the model already knows ranges 0-14 %. The worst day (10-29) is bad mainly on seen words (14 of its 21 errors).
- **D already tested the vocabulary idea for half of the reachable errors**: the V7 pool D trained on (1,051 kept
  sentences) contains 72 of the 180 unseen-word tokens, covering 11 of the 23 chain errors on unseen words; D was null.
  X[:5000] would cover 13 / 23 (+1), and the entire SBCSAE + Taskmaster-1 vocabulary (19,185 words) 18 / 23. So any
  conversational corpus can reach at most ~18 of 93 errors (19 %), without counting how many it would actually fix.
- Consistent with earlier real-data evidence: 7.21 HW1 (real in-home clips from other days, no gain on new days: +3 / +1)
  and the word-level split (real home clips fix seen words, not unseen ones); A18 real-video oracle ceiling ~4-5 errors.
- Limits: 193 clips, 7 days, per-model seed noise ~13 errors; effects under ~10 errors cannot be seen. The generator gap
  (+0.09 J WER) means synthetic clips teach less than real ones, but real clips of other days did not generalize either.

## 7.23 Directions beyond synthetic video: screener tests 1-4 (2026-11-28; Preyansh: "Yes, run them")
A directions workflow (3 generators + screener, `wf_0aaa2a17-b78`) ranked new levers by (gain x confidence) / cost; the
top four cheap ones run here. Code `asr_aug/synvid/a23/`, cluster `/scratch/pa2753/synvid/a23/`. Model = T0 soup a0.75
(rebuilt from seeds 1/3/7/42; the stock decode must reproduce the a25 predictions clip for clip), beam 10, CTC 0.1,
n-best 20, Qwen chain as a25_chain.py (baseline in-home 117 plain / 93 chain of 1,116 words). Offline confirmation set =
a19_s3_oov + a19_s3_test + a19_s3ov_test + a21_v34_test + t_val65 (255 clips, read sessions, no app context).

### 7.23.0 Pre-registration (written before any job ran)
- **T1 word-count prior in the chain.** Candidate score = vsr + 0.5 lm + w log N(n_words; a + b d, sigma^2), d = clip
  duration (frames / 25; primary, available on every set), secondary d = button hold time (in-home only). (a, b, sigma)
  fit on training-role references only: live = t_real_all for in-home, read = t_s3_train + t_s3ov_train for offline.
  w in {0, 0.5, 1, 2, 4, 8} picked leave-one-day-out on in-home (ties -> smaller). Pass: chain <= 85 AND D + I <= 32 AND
  S <= baseline chain S AND the offline pooled re-rank with the prior (median LODO w) is no worse than without. Stop flags
  (report, no tuning): < 25 % of del/ins clips have a word-count mismatch, or residual SD of words given d > 1.2.
  Hold times exist only for in-home (187 / 193), so the hold variant has no offline check.
- **T2 multi-view decode.** 9 fixed views: id, speed 0.9 / 1.1 (training resampler), 88-window shifts of 3 px in x and y
  (4 views), drop first / last 2 frames. Union of candidates; each candidate force-scored under every view (same quantity
  as the beam score; checked against the beam score on 5 clips, fail if > 0.05); mean over views; chain on the top 10.
  Pass: chain <= 83 AND offline pooled plain errors below stock AND the off-centre tercile (6.6 step 0 covariate)
  improves more than the near-centre tercile. Fail = stop, no tuning loop.
- **T3 test-time re-crop.** Premise corrected before running: "every in-home crop is clamped at the full 1080 width"
  (7.22.4) is about the C1 LTX first frame, not the decode crop. devcrop warps each frame to a mean face, so the decode
  crop is mouth-centred and scale-normalised already. T3 therefore starts as a CPU check: share of 96-box pixels that fall
  outside the source frame. VOID if < 10 % of in-home clips have > 2 % such pixels; only then a padded re-crop is built.
- **T4 BatchNorm statistics refresh (visual front end only, weights frozen, no labels).** Modes: per-clip, same-day
  (transductive), causal (same-day clips strictly earlier; primary, deployable). Full replacement of running stats by the
  average over adaptation clips. Pass (causal): plain <= 107 AND chain <= 85 AND 10-29 chain errors fall AND offline
  pooled plain <= stock + 1.
- **T5 bigger re-ranking LM (added 05:05, before its job ran; goal "improve WER").** The in-home chain has only ever used
  Qwen2.5-0.5B (the 1.5B rescoring in 3.4 was audio ASR). gemma-4-E2B-it is already on the cluster (no download). Same
  chain (top 10, app45, tidy), score = vsr + lam gemma, lam in {0.25, 0.5, 0.75, 1, 1.5} leave-one-day-out (primary);
  vsr + 0.5 qwen + lam gemma descriptive. Pass: chain <= baseline qwen chain - 8 AND offline pooled gemma re-rank (empty
  context, median LODO lam) <= qwen re-rank. `a23/code/a23_lmbig.py`, job 24968814 (ltx env, transformers 5.14; the qwen
  arm is recomputed there and must reproduce 93).
- **T3 check came back LIVE (a23_crop.py, job 24969480, 05:25)** -> **T3r, pre-registered before any decode**: devcrop's
  warpAffine uses BORDER_CONSTANT 0, so where the mouth box reaches past the camera frame the decode crop is black. Fill
  those pixels at test time (exact mask from the stored matrix: bilinear sample touches outside the image). Primary fill
  `rep` = edge propagation (approximates BORDER_REPLICATE, a one-line phone change); `gray` = .421*255 (normalised 0),
  descriptive. Clips without such pixels keep the original npz. T0 soup, views id, bn stock, chain as a25. Pass: chain
  <= 85 AND chain errors in the 44 clips with oof_frac > 0.02 fall by >= 25 % (36 -> <= 27) AND no offset tercile worsens
  by > 3 AND the unchanged clips' predictions are identical to the stock decode. No offline check is possible (no read
  clip has an out-of-frame pixel), so a pass needs new home data or the phone change to confirm.
- All comparisons: paired clip bootstrap 10k, seed 0. 193 clips give about +-20 errors and seed noise is about 13, so any
  in-home pass is a suggestion until the offline sets agree; a pass on T1 has only LODO behind it.

### 7.23.1 T5 result: gemma-4-E2B-it re-ranks worse than Qwen2.5-0.5B (2026-11-28 05:21, job 24968814, `a23/score/t5_T0.json`)
T0 soup n-best, same chain text. The qwen arm recomputed in the ltx env (transformers 5.14, torch 2.13, A100) gives 92 vs
a25's 93 (one near-tie flips across library versions); comparisons below are inside this one job.

| in-home (1,116 words) | errors | S / D / I |
|---|---|---|
| plain beam | 117 | |
| vsr + 0.5 qwen (deployed chain) | 92 | 53 / 28 / 11 |
| vsr + lam gemma, LODO (every day picks lam 0.25, the smallest) | 102 | 61 / 27 / 14 |
| vsr + 0.5 qwen + lam gemma, LODO (every day picks lam 0) | 92 | same as qwen |
| gemma at fixed lam 0.25 / 0.5 / 0.75 / 1 / 1.5 (descriptive) | 102 / 120 / 130 / 145 / 161 | |
| sentence oracle of the top 10 | 39 | |

gemma - qwen +10 [-1, 23]. Offline pooled (1,498 words, empty context): plain 77, qwen 74, gemma 73, combo 75. **T5 FAIL**:
the instruction-tuned 2B-effective Gemma is a worse sentence scorer for this patient's text than the 0.5B base Qwen, and
adds nothing on top of it. A bigger *base* LM (e.g. Qwen2.5-7B) would need a ~15 GB download (not done; asks first).

### 7.23.2 T3 check LIVE, T1 fail, chain numerics amendment (2026-11-28 05:20-05:26)
**T3 check (`a23/code/a23_crop.py`, CPU job 24969480, `a23/cov/crop_check.json`): the in-home decode crops ARE cut at the
camera frame.** Where the 96 mouth box (in the 256 mean-face frame) maps outside the source image, warpAffine fills black
(BORDER_CONSTANT 0; 82,917 / 82,917 such pixels are exactly 0 in the stored gray96 of the first clip checked). The C1
premise was wrong in its source but right in substance.

| set | clips | clips with > 2 % out-of-frame pixels | > 5 % |
|---|---|---|---|
| in-home | 193 | **44 (23 %)** | 28 |
| t_real_all (iPhone 15 Pro live, in training x4) | 112 | 7 | 2 |
| every read set (s3, s3ov, v34 train/test, OOV50, val65) | 787 | 0 | 0 |

| in-home group (T0 soup) | clips | words | plain errors | chain errors | chain rate |
|---|---|---|---|---|---|
| out-of-frame <= 2 % | 149 | 898 | 76 | 57 | 6.3 % |
| **out-of-frame > 2 %** | **44** | **218** | **41** | **36** | **16.5 %** |

So 39 % of the chain errors sit in 23 % of the clips, and those clips are the ones the reader never saw in training (the
6.6 step-0 "mouth far from centre" covariate is partly this: Spearman 0.45 with the out-of-frame share). By day the
>2 % clips are 7 / 5 / 19 / 5 / 6 / 1 / 1 of 47 / 21 / 62 / 15 / 24 / 14 / 10. Descriptive (no CI); T3r tests the fix.
Refill (`a23_refill.py`, CPU job 24969850): 103 clips have at least one such pixel, 2.45 M pixels filled, 98.8 % of them
exactly black before (the rest are bilinear edge blends).

**T1 FAIL (job 24969481, bf16; report flagged validation_failed for the chain-93 check, numbers below are internal to the
job).** Leave-one-day-out picks w = 0 on all 7 days, so chain+prior = chain (89 = 89); hold-time variant 97 (+8 [2, 16]).
Fixed w (descriptive): 0 / 0.5 / 1 / 2 / 4 / 8 -> 89 / 94 / 93 / 101 / 97 / 125. Stop flag hit: residual SD of word count
given clip duration 1.78 words (> 1.2); hold time = clip duration (r 0.9993, median offset 0.55 s), so the log adds
nothing the encoder does not already see. Fits: live words = 0.54 + 2.45 s (sigma 2.0), read -1.88 + 2.36 s (sigma 1.29).
Closed.

**Amendment (before any T2 / T3r / T4 readout): chain numerics.** The same T0 n-best gives chain 93 (a25, bf16), 92 (T5
job, ltx env) and 89 (T1 job, latentsync env, A100): Qwen log-probs differ by up to 0.57 nats between runs (median 0,
p90 0.12) and near-ties flip. Re-ranking noise from numerics alone is therefore ~4 errors. From here every a23 readout
scores the LM in fp32 (`DTYPE=fp32`) and every chain threshold is relative to the baseline chain bc computed in the same
run: T1 <= bc - 8 and D+I <= bc's D+I - 7; T2 <= bc - 10; T3r and T4 <= bc - 8 (T4 plain <= 107 unchanged; the beam is
deterministic on one GPU type). T1 is rerun in fp32 (job 24969945) for the record.
- **T1 fp32 rerun (job 24969945)**: baseline chain 93 = a25 exactly (fp32 removes the numerics noise; plain 117). Chain +
  duration prior LODO 95 (55 / 28 / 12; picks w = 0 on 6 days, 1 on 11-03); hold variant 98. Offline pooled: prior changes
  nothing (77 / 74). **T1 FAIL confirmed, closed.** Decodes for T2 / T3r / T4 + stock check submitted 05:54 (soup built on
  BigPurple, job 30276631, md5 3bf26624..., copied to Torch): 24972001 stock, 24972002 tta, 24972003-05 bn causal /
  sameday / perclip, 24972006-07 fill rep / gray; all pinned to a100, torch_pr_39_tandon_advanced.

### 7.23.3 T4 result: BatchNorm statistics refresh hurts (2026-11-28 06:11, jobs 24972098-100, a100, `a23/runs/bn_*`)
Visual front end has 20 BatchNorm layers (stem + 16 in blocks + 3 downsample), all refreshed; weights frozen, no labels.
Plain beam errors (T0 soup stock: in-home 117 / 1,116; offline pooled 77 / 1,498):

| mode | in-home | offline pooled | s3ov_test | v34_test | val65 |
|---|---|---|---|---|---|
| stock (a25) | 117 | 77 | 24 | 22 | 22 |
| causal (primary; same-day earlier clips) | **142** | 77 (offline = stock by design) | 24 | 22 | 22 |
| same-day (transductive) | 141 | 94 | 30 | 28 | 27 |
| per-clip | 135 | 96 | 32 | 29 | 26 |

**T4 FAIL (plain <= 107 required; every mode is worse than stock by 18-25 errors in-home and per-clip / same-day also
harm the read sets by 17-19).** The front end needs its training statistics; recording-condition shift is not a
BatchNorm-statistics shift that can be re-estimated from ~70-frame clips or one day. Closed, no tuning (pre-registered).

### 7.23.4 T6 pre-registration: train the reader to ignore out-of-frame wedges (2026-11-28 06:20, before any job ran)
The reader never saw spatial black wedges in training (time masking blanks whole frames; the affine shake pads with
border replicate), but 23 % of in-home crops carry one. T6 = T0 recipe (a25_t.sbatch flags exactly) + `--aug-oof 0.3`:
with probability 0.3 per training clip, a black (0) half-plane enters the 96 box from one edge (side uniform, tilt
+-20 deg, depth 2-35 % of the box at clip start and end, linear drift), after the photometric family and before the 88
crop (`a23/code/a23_patch_t6.py` -> `a23/code/train/`; with `--aug-oof 0` the patched trainer is the T0 path exactly, no
extra random draws). Test crops unchanged (deployable without a phone change). Control **T0t** = the same patched
trainer with `--aug-oof 0`, same seeds, trained on Torch, so hardware and rerun noise are matched (T0 itself was trained
on BigPurple). Seeds 1/3/7/42 -> uniform soup + WiSE 0.75 (a25_soup.sbatch), fp32 chain.
Primary: T6oof - T0t. Pass: chain <= T0t chain - 8 AND offline pooled plain <= T0t + 2 AND chain errors in the 44 clips
with > 2 % out-of-frame pixels fall. T0t - T0 is reported as the rerun-noise reference.

### 7.23.5 T3r result: filling the out-of-frame pixels does not fix those clips (2026-11-28 06:18, decodes 24972095-96, readout 24975411, `a23/score/t3r.json`)
Stock decode first reproduced the a25 T0 soup predictions on all 448 clips, n-best included (job 24972094), so the
harness is exact. fp32 chain, baseline = that stock decode (plain 117, chain 93):

| fill | plain | chain [95 % CI vs stock] | 44 clips > 2 % out-of-frame: plain / chain (stock 41 / 36) | offset terciles chain change |
|---|---|---|---|---|
| rep (edge propagation, primary) | 121 | 89, -4 [-15, 5] | 45 / 33 | 0 / +2 / -6 |
| gray (.421*255) | 119 | 90, -3 [-13, 4] | 42 / 33 | 0 / 0 / -3 |

**T3r FAIL** (chain <= 85 and the 44-clip group <= 27 both missed). The black wedge itself is not what makes those
clips hard: with the pixels filled the beam is no better (plain +2 / +4), and the 3-error chain gain is inside noise.
The high error rate of the out-of-frame clips is the framing (face close to the camera, mouth near the frame edge,
low angle), not the fill value. No phone border-mode change is recommended on this evidence. T6 (training with wedges)
was submitted before this readout and runs as pre-registered.

### 7.23.6 T6 result: wedge-trained reader -6 vs its control, not significant, not via the wedge clips (2026-11-28 07:40)
Soups a0.75 (a25_soup.sbatch, jobs 24975294 / 24975304), fp32 chain (readouts 24982309, 24982538; the second has
baseline T0t, so its "plain != 117" validation line is expected and the numbers stand):

| model (4-seed soup) | in-home plain | chain | 44 out-of-frame clips chain | offline pooled plain / chain |
|---|---|---|---|---|
| T0 (BigPurple, a25) | 117 | 93 | 36 | 77 / 74 |
| T0t (same recipe, Torch rerun; control) | 120 | 89 | 33 | 78 / 73 |
| **T6oof (+ wedge aug 0.3)** | 114 | **83** | 32 | 77 / 67 |

T6oof - T0t: chain -6 [-19, 5], plain -6 [-16, 2]. T6oof - T0: chain -10 [-22, -1]. Rerun noise T0t - T0: chain -4
[-10, 1], plain +3. **T6 FAIL as pre-registered** (chain <= T0t - 8 = 81 missed by 2; offline no harm, group fell by
only 1). The direction is positive on every summary, but the mechanism is not supported: almost none of the gain is in
the out-of-frame clips. Read as "maybe a small general regulariser", inside rerun noise.

**Replication R2 (pre-registered here, before any R2 job):** both arms again on seeds 2 / 4 / 5 / 6 (same flags), new
4-seed soups. T6 is confirmed only if R2's T6oof - T0t chain diff <= 0 AND the pooled two-pair paired clip bootstrap
(per-clip sum of the R1 and R2 differences, 10k, seed 0) has CI upper < 0. Secondary (descriptive, same jobs): 8-seed
soups per arm (seeds 1 2 3 4 5 6 7 42) vs the 4-seed soups.

### 7.23.7 T2 and T6 replication results (2026-11-30 02:03, one fp32 readout, job 25159446, `a23/score/final723.json`)
Torch was unreachable 2026-11-28 08:40 to 2026-11-30 01:50 (outage, then a new Microsoft device-code login); every job
had finished on 11-28. All 8 R2 trainings reached step 1000 (T6oof seeds 2 and 4 were pre-empted once and resumed).
One chain job scores every model against the same stock baseline (plain 117, chain 93 = a25), so all rows are comparable.

| model | seeds | in-home plain | chain | offline pooled plain / chain |
|---|---|---|---|---|
| T0 stock (BigPurple, a25) | 1 3 7 42 | 117 | 93 | 77 / 74 |
| T2 tta (T0 + 9 views, mean forced score) | 1 3 7 42 | 118 | 95 | 76 / 71 |
| T0t (same recipe, Torch) | 1 3 7 42 | 120 | 89 | 78 / 73 |
| T6oof (wedge aug 0.3) | 1 3 7 42 | 114 | 83 | 77 / 67 |
| T0tR2 | 2 4 5 6 | 115 | 86 | 80 / 72 |
| T6oofR2 | 2 4 5 6 | 123 | 91 | 82 / 71 |
| T0t8 (8-seed soup, descriptive) | all 8 | 117 | 85 | 80 / 71 |
| T6oof8 (8-seed soup, descriptive) | all 8 | 113 | 90 | 80 / 70 |

- **T2 FAIL**: chain 95 (needs <= 83), +2 [-6, 12] vs stock; offline plain 76 < 77 met; the off-centre tercile gained 2
  and the near-centre tercile lost 4. The union of 9 views has a better candidate oracle (33 vs 39) but the mean forced
  score ranks them no better. Closed, no tuning.
- **T6 not replicated, FAIL**: R2 T6oofR2 - T0tR2 chain **+5** (rule needs <= 0), plain +8. Pooled R1 + R2 (`a23_pool.py`,
  per-clip sum of both differences, 10k, seed 0): chain -1 [-18, 16], plain +2 [-7, 12]. 8-seed soups (descriptive):
  T6oof8 - T0t8 chain +5. The R1 -6 was rerun noise. Closed.
- **What R2 shows instead (descriptive):** three 4-seed soups of the *same* T0 recipe give chain 93 / 89 / 86 and plain
  117 / 120 / 115. Soup-to-soup spread (7 chain errors) is as large as every effect tested in 7.22-7.23, so a single
  soup vs single soup comparison cannot resolve anything below ~8 errors. T0t8 - stock chain -8 [-19, -1] is one of
  several descriptive pairs and is not claimed.

### 7.23.8 T7 pre-registration: output-level ensemble of the existing soups (2026-11-30 02:07, before any T7 job)
Rationale: the models differ by up to 7 chain errors at the same recipe, so averaging their *outputs* (not weights) should
cut that variance and usually lowers error. Members = **all five** 4-seed soups that exist (T0 stock, T0t, T6oof, T0tR2,
T6oofR2), none chosen by test score; the 8-seed soups are left out because they are weight averages of the same seeds.
No training. Code `a23/a23_ensdec.py` (one job, imports a23_decode: each member's beam search with id view, union of all members'
top-20 distinct candidates keyed by normalised text, every candidate force-scored by every member, per-candidate member
scores and producing members saved) + `a23/a23_ens.py` (CPU: builds usr2_eval-format predictions per ensemble; score =
mean of member forced scores over the candidates produced by the ensemble's own members). Ensembles: **E5** = all five
(primary); **E2a** = {T0t, T6oof} (R1 soups); **E2b** = {T0tR2, T6oofR2} (R2 soups). Checks: forced score vs h.score on
the first 5 clips per member (fail > 0.05), and each member alone (own candidates, own scores) must reproduce its stored
top-1 on >= 445 / 448 clips (rebuilt WiSE checkpoints = the evaluated ones). fp32 chain, baseline stock in the same run.
**Pass (all):** E5 chain <= bc - 10 (83) AND E5 vs stock chain paired bootstrap CI upper < 0 AND E5 offline pooled
plain <= stock (77) AND E2a chain <= mean(T0t, T6oof chain) AND E2b chain <= mean(T0tR2, T6oofR2 chain) (ensembling
helps in both independent pairs). Fail = stop, no member or weight tuning. Cost if it passes: 5 encoder + decoder passes
per clip at inference (server side); a distillation or 2-member follow-up would be a new pre-registration.
- **Amendment 7.23.8a (2026-11-30 02:11, T7 job 25161350 still pending, no T7 output exists).** An adversarial review
  (workflow `wf_44ad0188-06f`: code and rule-implementation reviewers found no defect; methodology reviewer found these)
  showed the rule above was weak: the -10 bar equals the best single member (T6oof, 83) and its CI was already < 0 vs
  stock; stock is the worst member (regression to the mean); the e2a / e2b guards pass about half the time by chance; the
  bar was written with every member's test score known. **Replaced, before any T7 output, by (all required):**
  (1) E5 chain <= min of the five members' chain AND <= their mean - 5 (members scored in the same run);
  (2) paired clip bootstrap of E5 vs the per-clip mean of the five members' chain errors, CI upper < 0;
  (3) E5 in-home plain <= mean of the members' plain (the gain is not only from the re-rank);
  (4) offline pooled: E5 plain <= stock (77) AND E5 chain (re-rank, empty context) <= the members' mean;
  (5) e2a <= min(T0t, T6oof) AND e2b <= min(T0tR2, T6oofR2) (each 2-model ensemble beats its better member).
  Descriptive: E5 vs stock; oracle of E5 vs members (the union pool is larger than any member's, so a pass is checked
  against "bigger pool" by the oracle row). Disclosure: thresholds were set with the members' test numbers known, so even
  a pass is a suggestion until new in-home days agree. Implemented in `a23_chain.py` (block `t == "e5"`); dry run on
  stand-in tags (CPU job 25161583) checks the code path only.

### 7.23.9 T7 result: the ensemble decodes better but re-ranks worse (2026-11-30 03:10, jobs 25161350 + 25161667, `a23/score/t7.json`)
Harness exact: forced score = beam score to 2.3e-5 on 500 candidates; each member alone reproduces its stored top-1 on
448 / 448 clips (rebuilt WiSE checkpoints = the evaluated soups). Union of five members' top-20: 32.7 candidates per
in-home clip. fp32 chain, all in one run:

| model | in-home plain | chain | re-rank helps / hurts (clips) | top-10 oracle | offline plain / chain |
|---|---|---|---|---|---|
| five members (stock, T0t, T6oof, T0tR2, T6oofR2) | 117 / 120 / 114 / 115 / 123 (mean 117.8) | 93 / 89 / 83 / 86 / 91 (mean 88.4) | 20-25 / 2-5 | 34-39 | 77-82 / 67-74 |
| **E5 (all five)** | **112** | **96** | 19 / 7 | 34 | 77 / 73 |
| E2a (T0t + T6oof) | 114 | 90 | 23 / 5 | 35 | 78 / 74 |
| E2b (T0tR2 + T6oofR2) | 120 | 91 | 22 / 7 | 33 | 82 / 74 |

**T7 FAIL (7.23.8a):** (1) chain 96 vs min 83 / mean - 5 = 83.4 no; (2) vs per-clip member mean +7.6 [0.0, 17.4] no;
(3) plain 112 <= 117.8 yes; (4) offline chain 73 > 71.4 no; (5) e2a 90 > 83, e2b 91 > 86 no. Vs stock (descriptive):
chain +3 [-5, 14], plain -5 [-15, 3]. Mechanism (label-free): averaging packs the top-10 closer (median top-1 to top-10
score gap 7.5 vs 7.9-8.2 for every member), so at the fixed LM weight 0.5 the re-ranker overrides the reader more
often and hurts 7 clips. The ensemble's better beam (best plain of any model) is lost in the chain. Re-tuning the LM
weight for the ensemble would be a new, post-hoc test on the same 193 clips; not run (pre-registered: no weight tuning).

### 7.23.10 Where 7.23 stands (2026-11-30)
Seven screener tests plus one replication, all pre-registered, none confirmed: T1 word-count prior, T2 multi-view decode,
T3r out-of-frame fill, T4 BatchNorm refresh, T5 gemma re-rank, T6 wedge augmentation (R1 -6, R2 +5, pooled -1
[-18, 16]), T7 output ensemble. The deployed chain (T0 soup + Qwen2.5-0.5B, 93 / 1,116) stays. The binding constraint
is measurement: three soups of one recipe span 86-93 chain errors, and 193 clips give a paired CI of about +-10, so
effects under ~8 errors cannot be seen on this test set. What could still move it: (a) new in-home recording days
(more test clips is the only thing that shrinks both noise terms); (b) a bigger *base* re-ranking LM (only
Qwen2.5-0.5B and gemma-4-E2B-it are on the cluster; Qwen2.5-1.5B / 3B is a 3-6 GB download, not done without OK). Update: (b) was run as T8 (7.23.11-12) and failed; (a) remains.

### 7.23.11 T8 pre-registration: a bigger base re-ranking LM (2026-11-30, before any T8 score; Preyansh: "Yes, download")
Qwen/Qwen2.5-3B (base, revision 3aab1f19, 6.2 GB, Qwen Research License = non-commercial research use) downloaded to
`/scratch/pa2753/synvid/models/Qwen2.5-3B`. T8 = the deployed chain exactly (`a23_chain.py`: first 10 distinct n-best
entries, app45 context, tidy, vsr + 0.5 lm, fp32) with only `--lm` swapped from Qwen2.5-0.5B to Qwen2.5-3B, separate LM
cache `a23/lm3b`. No weight tuning, no grid. Applied to the n-best of all five 4-seed soups (stock, T0t, T6oof, T0tR2,
T6oofR2), so the LM swap is measured five times on the same 193 clips; the 0.5B reference = `a23/score/t7.json`
(same files, fp32). Evaluated by `a23_t8.py` (per-clip counts from both reports). **Pass (all):**
(1) stock n-best: chain 3B <= chain 0.5B - 8 (93 -> <= 85);
(2) stock n-best: paired clip bootstrap of 3B - 0.5B (10k, seed 0), CI upper < 0;
(3) the other four soups: 3B <= 0.5B on each, AND mean difference over the four <= -5;
(4) offline pooled (stock n-best, empty context): 3B chain <= 0.5B chain (74).
Descriptive: pooled bootstrap of the per-clip sum of the five differences; plain is unchanged by design. A pass makes
3B the re-ranker candidate (cost: ~6x the LM compute of 0.5B per clip on the server); fail = closed, no other LM size.
- **Amendment 7.23.11a (before reading any T8 output; review workflow `wf_80316931-6fe`).** Operative thresholds are the
  evaluator's relative ones on the fp32 0.5B reference `t7.json` (stock chain 93 there). Guards added to `a23_t8.py`:
  same offline pool in both reports (255 clips, same roles, same offline plain); the 3B cache must hold LM scores that
  differ from the 0.5B cache (catches a silent reuse of 0.5B scores, which would read as a fake null); per-soup counts of
  clips whose chain changed. The four other soups are correlated checks on the same clips, not independent replications;
  the pooled 5-soup CI is reported next to the verdict. Scope: a FAIL closes only "3B dropped in at weight 0.5", not
  bigger LMs in general. Exploratory, never a pass criterion: label-free scale ratio r = median within-clip SD of 3B LM
  scores / 0.5B's (stock in-home top-10), and the chain re-picked at lam = 0.5 / r for both LMs (only shown if the
  re-pick code first reproduces both reports' lam 0.5 counts exactly).

### 7.23.12 T8 result: Qwen2.5-3B re-ranks worse than 0.5B on every soup (2026-11-30 09:28, job 25199062, `a23/score/t8_qwen3b.json`)
Guards held: 1,930 / 1,930 shared candidate LM scores differ between the two caches (real 3B scores), same offline pool.

| n-best of | plain | chain 0.5B | chain 3B | 3B - 0.5B | clips better / worse | offline chain 0.5B / 3B |
|---|---|---|---|---|---|---|
| stock | 117 | 93 | 99 | +6 [-5, 16] | 4 / 12 | 74 / 74 |
| T0t | 120 | 89 | 95 | +6 | 6 / 14 | 73 / 76 |
| T6oof | 114 | 83 | 92 | +9 | 3 / 12 | 67 / 71 |
| T0tR2 | 115 | 86 | 94 | +8 | 3 / 12 | 72 / 77 |
| T6oofR2 | 123 | 91 | 102 | +11 | 2 / 13 | 71 / 82 |

**T8 FAIL** (clauses 1-3 fail, 4 holds on stock only). Pooled five-soup per-clip sum +40 [1, 79] (correlated checks,
descriptive). Exploratory (7.23.11a, not a criterion): the 3B scores are not differently scaled (within-clip SD ratio
1.02, lam' = 0.49); re-picked at 0.49 the 3B chain is still +6 to +11 on every soup (the re-pick reproduced every lam 0.5
count exactly first). So the bigger base LM is a worse judge of this patient's sentences, not a mis-weighted one; with
T5 (gemma-4-E2B-it worse) this closes "bigger general LM" for the in-home re-rank. Qwen2.5-3B stays on the cluster
(`models/Qwen2.5-3B`, 5.8 GB).

## 7.24 Meeting gaps: lighting, learning rate, augmentation, 5,000-sentence corpus, phone-call text (pre-registration 2026-12-02 18:45, before any job; Preyansh: "Yes, pre-register")
Gaps left after the 7.22 meeting list was checked (2026-12-02): Q1 lighting never isolated; Q4 the 5,000-sentence pool never
trained (7.22 stage-2 trigger not met) and "his phone-call text dataset" never checked; Q6 learning rate never varied,
augmentation from papers covered only by Synt++ double BN. The phone-call text is not in the repo, the v1.8 / semg2 packages,
Slack, Notion or meeting notes; Preyansh: "check for phone call dataset on the net ... it should be a verbal conversational
one" -> web search 7.24.5. Literature for W and L: workflow `wf_5c66b694-8b1` (two searchers, numbers read in the papers'
text; sources marked unverified are not used). Code `asr_aug/synvid/a24x/`, cluster `/scratch/pa2753/synvid/a24x/`.

### 7.24.0 Rules shared by every item (frozen)
- **Base** = T0: Tianyu v1.8 split / recipe (`a25_t.sbatch`): 1,000 updates, AdamW lr 2e-5, warmup 100, linear decay, accum 4,
  v1.8 aug (speed 0.85-1.15, trunc 0.3, affine, photometric p 0.8 = contrast x0.7-1.3, brightness +-25, gamma exp(+-0.35),
  blur, noise), 4-seed uniform soup + WiSE 0.75, beam 10, CTC 0.1, n-best 20, Qwen2.5-0.5B chain (`a23_chain.py`, fp32,
  app45, top 10, lam 0.5). Synthetic arms use `usr2_ft_d.py` / `d_t.sbatch` with pool `x1200_v7` (1,051 V7 clips).
- **Reference = T0 member mean** (7.23.7: one soup vs one soup cannot see < ~8 errors). Three T0-recipe soups exist: stock
  (BigPurple, seeds 1/3/7/42, plain 117 / chain 93), T0t (Torch, same seeds, 120 / 89), T0tR2 (Torch, seeds 2/4/5/6,
  115 / 86); mean 117.3 / 89.3. Per-clip reference = per-clip mean of the three (as 7.23.8a rule 2). The three are rescored
  in the same chain run as every arm, so every row is comparable.
- **Training arms: screen, then replicate.** Screen = one 4-seed soup (seeds 1/3/7/42). Screen pass = chain <= reference - 8
  AND paired clip bootstrap vs the per-clip reference, CI upper < 0. Only a screen pass triggers a replication soup (seeds
  2/4/5/6, same arm, plus the arm's own control where the contrast is not against T0). **Confirmed help (all):** (1) the
  replication soup alone <= reference - 5; (2) pooled R1 + R2 per-clip sum vs 2 x per-clip reference (`a23_pool.py`), point
  <= -16 and CI upper < 0; (3) mean plain of R1, R2 <= reference plain (the gain is not only the re-rank's); (4) offline
  pooled (255 read clips) plain of R1 and R2 each <= 80 (the worst T0-recipe soup, 7.23.7). **Harm** = screen CI lower > 0
  (reported without replication). Anything else = no change.
- Statistics: paired clip bootstrap over the 193 in-home clips, 10k, seed 0; counts only in the repo. Arm names, seeds,
  thresholds fixed here; nothing (arm, LR, lam, transform, threshold) changes after any in-home number of that item is seen.
  Every result is reported. A pass stays a suggestion until new in-home days agree (193 clips, 7 days).
- Data rules unchanged: A18 leak rule vs every eval transcript (193 in-home, B70, all scored roles) for any generated
  sentence; in-home video stays on Torch; BigPurple only for generation inputs (MacBook first frames + text) and mirrored
  a25 training roles; downloads only after Preyansh's OK; no write under /scratch/th3482.

### 7.24.1 L: is lighting behind the day effect? (meeting Q1; ~3 GPU-h)
Known: 7.21 crop audit medians, in-home brightness 98 / contrast 32.5 vs s3 86 / 23.3, s3ov 96 / 25.5, v34 81 / 24.4, real
85 / 31.1 (in-home p10-p90 80-118 / 23-44). 7.22.14: the day effect sits on seen words (10-29: 14.3 % vs 0-7 % on other
days), the unseen-word share is flat. 7.23.3 T4 already ran label-free BatchNorm statistic re-estimation per clip / per
day / causal (the literature's "Test B", Schneider 2006.16971, Tent 2006.10726): it hurt, so it is not repeated. Literature:
no paper measures lip-reading WER against controlled brightness / contrast; the one lighting-binned VSR table (GLip
2509.16031 Tab. 3, annotated bins) shows a U-shape of 2-6 points on LRS models; published USR / Auto-AVSR recipes have no
photometric aug at all, ours has p 0.8; WildVSR 2311.14063 Sec. 5 attributes in-the-wild loss to head pose and clip length.
- **L1 descriptive (CPU job)** from the decode crops (`gray96`, centre 88, frames not `missing`) of every in-home clip and every
  T0 training / val / offline clip: brightness (mean grey), contrast (SD), p5-p95 range, temporal flicker (median |change of
  frame mean|), Laplacian sharpness; and the non-light capture factors WildVSR names: clip length, head-pose proxies from the
  stored landmarks (`points`: left-right mouth-corner depth asymmetry is not available in 2D, so roll angle of the mouth-corner
  line and horizontal centre offset of the mouth in the face crop), mouth scale (`matrix` scale), missing-frame share,
  out-of-frame share (7.23.2 `oof_frac`). Outputs: (a) per-day medians and the one-way ICC by day of brightness and contrast;
  (b) Spearman of each factor vs the per-clip reference chain errors / word and vs seen-word errors / seen words (clip
  bootstrap CI); (c) share of in-home clips outside the range the training rows cover after the photometric aug (training
  p1-p99 of brightness widened by +-25, of contrast by x0.7-1.3); (d) 10-29's rank among the 7 days on each factor.
  **Frozen reading**: "lighting is a candidate" if brightness or contrast has |rho| >= 0.20 with CI excluding 0 in (b) OR
  10-29 is the extreme day (rank 1 or 7) on brightness or contrast; "another capture factor is a candidate" by the same rule
  for the non-light factors; both can hold.
- **L2 test-time photometric matching (decode only; primary for Q1)**: view `pm` maps each in-home clip's grey levels with one
  affine map for all its frames, (g - m_clip) * (s_ref / s_clip) + m_ref, clipped 0-255, so its mean / SD equal the training
  reference (m_ref, s_ref) = row-weighted median over the T0 training rows (s3 240 + s3ov 262 + real 112 x4), computed by L1
  and written to `a24x/l/ref.json` before any L2 decode. Label-free and causal (only the clip itself). Decoded with the three
  T0-recipe soups (`a23_decode.py` + new views, id / bn stock), chain as deployed; same views on the 255 offline clips.
  Readouts: (i) pooled in-home chain and plain over the three soups vs their identity decodes; (ii) 10-29 pooled chain
  errors (21 clips); (iii) between-day SD of chain WER. **"Global lighting explains part of the day effect"** = (ii) falls
  >= 25 % with paired CI upper < 0 on the 10-29 clips. **"Rejected"** = (ii) and (i) each move by <= 10 % AND no L2s view
  inside the observed in-home range (brightness shifts up to -24, contrast down to x0.75) moves pooled plain by > 5 %.
  Otherwise "inconclusive". **Deployable help** (separate claim) = (i) chain <= -24 pooled (-8 per soup) with CI upper < 0
  AND offline pooled plain under `pm` <= identity + 9 (+3 per soup).
- **L2s graded sweep (same job, descriptive, gives the dose-response)**: global transforms of all in-home crops: brightness
  -24 / -12 / +12 / +24, contrast x0.75 / x0.87 / x1.15 / x1.30 (about the clip mean), gamma 0.70 / 1.42; three soups,
  plain + chain vs identity. **Reverse control `pmh`**: the 255 offline read clips mapped to the in-home median mean / SD
  (computed by L1): if read-clip errors rise by > 10 %, the reader is sensitive in the home direction.
- **L3 widened photometric aug (training arm, conditional)**: runs only if L1 (c) >= 20 % of in-home clips are outside the
  covered range OR any L2s view moves pooled plain by >= +10 % OR L2 reads "explains". Arm `Lph` = T0 with contrast
  x0.7-1.6 and brightness +-35 (new flag `--aug-photo-wide`, everything else unchanged; ranges from the literature pass,
  in-home contrast is 1.39x s3). Screen / replicate rule of 7.24.0.
- Limits stated now: L tests global brightness / contrast / gamma; directional light, shadows, glare, white balance (crops are
  grey) and the patient's state on a day are not separated. Whether the HW2 *same-day* training gain is lighting would need
  HW2-style retraining on matched crops (5 folds x 4 seeds x 2 arms); not in this plan.

### 7.24.2 R: learning rate x synthetic share (meeting Q6, LR; 16 trainings, ~11 GPU-h)
Literature: no paper sweeps LR (or a per-sample synthetic loss weight) at fixed data when real data is already sufficient;
SynthVSR 2303.17200 mixes synthetic with no LR change; staged lower-LR real-only tails exist (SynthASR 2106.07803, no ablation).
Arms, 1,000 updates, all else T0 or D30_1k2: `T0_lr1`, `T0_lr4` (real only, lr 1e-5 / 4e-5), `D30_lr1`, `D30_lr4` (share 0.30,
`x1200_v7`, lr 1e-5 / 4e-5). Existing at 2e-5: T0 (three soups), D30_1k2 (one soup, Torch, seeds 1/3/7/42).
- **Primary**: synthetic effect at each LR, D30_lr - T0_lr (one soup each, same seeds), per-clip paired. Screen pass = <= -8
  with CI upper < 0 -> replicate both arms of that LR at seeds 2/4/5/6; confirmed = pooled R1 + R2 difference <= -16 with CI
  upper < 0, plus 7.24.0 (3)-(4) for the D arm. Two LRs = two chances; the replication carries the error control.
- **LR without test labels**: per family (T0, D30) the "val LR" = argmin val65 soup a0.75 WER over {1e-5, 2e-5, 4e-5}
  (val65 = 65 MacBook read clips, never in-home; ties -> 2e-5); in-home of the val LR reported. T0_lr - reference is
  descriptive only (choosing a real-only LR on in-home would be test tuning).
- WiSE alpha stays 0.75 (its optimum may move with LR; a1.0 numbers reported, not used).

### 7.24.3 W: synthetic-specific training strategies from the literature (meeting Q6, augmentation; ~7 GPU-h)
Picked by the literature pass (verified sources only; JODAL / R2S domain-adversarial results were prose-only or unreadable,
so no adversarial arm). All use `x1200_v7`, share 0.30, 1,000 updates, seeds 1/3/7/42; contrast vs the reference AND vs
D30_1k2 (descriptive).
- **W1 `tv` task-vector scaling (no training; SYN2REAL 2406.02925, lam best 0.3-0.5, Sec. 5.5)**: W = (1 - lam) T0t_wise +
  lam D30_1k2_wise (both WiSE 0.75 of 4-seed soups, same seeds, Torch; linear, so equal to scaling the synthetic task vector
  before WiSE). lam = 0.5 primary (fixed, no selection); 0.3 descriptive. Replication (only on a screen pass) needs D30_1k2
  R2 (4 trainings) and uses T0tR2.
- **W2 `D30_fz` front-end frozen on synthetic forwards (Zheng 2011.11564 Tab. 2: encoder frozen on synthetic, 70:30 mix
  1.45 -> 1.26 normalised OOV WER)**: on synthetic forwards the visual front-end gets no gradient and its BatchNorm runs in
  eval mode; real forwards unchanged (new flag `--syn-freeze-fe`). Differs from the null `dbn` arm (which still trained the
  front-end weights on synthetic clips). Targets the pre-re-rank harm (+17 plain at 30 %).
- **W3 `D30_tail` mixture then real-only tail (SynthASR 2106.07803 stage 4; 2211.16066 Sec. 4.3)**: share 0.30 for updates
  1-600, real only for 601-1000 (new flag `--syn-end 600`), linear decay unchanged (LR ~8e-6 at update 600). The reverse of
  the null DC curriculum; differs from 7.19 PS (synthetic-only pre-train). Lowest prior of the three (no ablation in either
  source).
- Each W arm: screen / replicate rule of 7.24.0 against the reference.

### 7.24.4 S: longer schedule and the 5,000-sentence pool (meeting Q4; stage A ~24 GPU-h; stage B ~150 GPU-h + ~8)
At 1,000 updates and share 0.30 a run sees ~1,200 synthetic samples, so a 5,000-clip pool is mostly unseen (7.22.4). Stage 2
of 7.22 was not triggered under its frozen rule; this is a new test at the meeting's request with its own baseline.
- **Stage A (no generation)**: `T0_3k` = T0 at 3,000 updates (warmup 100, linear decay over 3,000, eval every 100 on val65),
  two soups (seeds 1/3/7/42 and 2/4/5/6) because it is the baseline of two contrasts; `D30_1k2_3k` = share 0.30,
  `x1200_v7` (~3,600 synthetic samples, each clip ~3.4x), one soup.
- **Stage B (needs Preyansh's go-ahead for ~150 H200 GPU-h; V7 one-stage ~2.3 min / clip from the 7.22 G logs)**: 3,800 new
  sentences generated with V7 exactly as 7.22.10 (MacBook first frames, templates `random.Random(20261228)`, whisper check +
  retry, devcrop, `a21_post.py`); Torch preemptible + BigPurple twins. Text = P (7.24.5) if its download is approved and it
  yields >= 3,800 usable utterances, else X[1200:5000] (frozen 7.22.6). Pool `x5k_v7` = `x1200_v7` + the new kept clips.
  Arm `D30_5k_3k`: share 0.30, 3,000 updates, one soup (+ replication on a screen pass).
- **Primary (Q4)**: D30_5k_3k vs T0_3k (per-clip mean of its two soups) with the 7.24.0 screen / replicate rule, T0_3k in
  place of the T0 reference (and its offline plain mean + 3 as clause (4)'s bar). **Diversity**: D30_5k_3k - D30_1k2_3k,
  descriptive (with P as source, pool size and text source change together; stated). **Schedule**: T0_3k - reference and
  D30_1k2_3k - T0_3k, descriptive.
- Stage B is not gated on stage A's in-home numbers (the go-ahead is a cost decision); stage A is reported either way.

### 7.24.5 P: phone-call conversational text (meeting Q4; CPU)
Web search (workflow `wf_16977678-428`, two searchers + verifier, official pages re-opened, nothing downloaded):
- **Pick: Switchboard-1 word transcripts, MSU / ISIP release mirrored as OpenSLR SLR5** (`switchboard_word_alignments.tar.gz`,
  49 MB): real two-party US telephone conversations between strangers on assigned everyday topics, ~2,430 conversations,
  ~3M words, > 500 speakers; OpenSLR lists it "Unrestricted" (cite Switchboard / ISIP; the audio is LDC97S62).
- Runners-up: SwDA (same Switchboard text, utterance-segmented CSV, GPL-2.0 / HF CC BY-NC-SA 3.0, adds no sentences);
  CABank CallHome English (120 casual family calls, free on TalkBank with citation, CHAT format). Fisher is LDC-paid; AIxBlock
  call-centre text is ASR output (not human transcripts); all excluded.
- **Chosen by licence, size and "real two-party telephone speech" only, never by overlap with test words.**
- Prep (`a24x/p_prep.py`, CPU job, after the download OK, into an empty dir): merge each speaker's word segments into
  utterances; drop noise / laughter / partial-word / hesitation tokens and utterances with unintelligible marks; 3-12 words;
  numbers as words; A18 leak rule vs every eval transcript; 3,800 drawn by `random.Random(20261202)`, stored in random order,
  frozen jsonl + sha256 before generation. Descriptive only: length distribution, word types, vocabulary overlap with X.

### 7.24.6 Order, cost, placement
1. L1 (CPU job) -> L2 + L2s + pmh (Torch decode, ~3 GPU-h) -> L3 only if triggered (~3 GPU-h).
2. R (16 trainings), W1 (decode), W2 + W3 (8 trainings) in parallel: Torch preemptible a100 / h100 / h200 + l40s; BigPurple
   twins allowed (mirrored a25 roles; first copy to start runs, the other is cancelled).
3. Stage A (12 trainings x 3,000 updates).
4. P download + prep after the download OK; stage B after the cost go-ahead.
Total without stage B ~45-50 GPU-h; stage B ~155 GPU-h. One readout (`a24x/a24x_read.py`) scores every arm and the three T0
soups in the same chain run; replications are submitted only by that readout's screen verdicts.

### 7.24.7 Amendment 7.24a (2026-12-02, before any 7.24 job; review workflow `wf_62a5350b-19e`: statistics, cluster feasibility, meeting coverage)
Replaces or adds the clauses named; everything else in 7.24.0-7.24.6 stands. (First review attempt died on the usage limit;
the rerun is the one recorded.)

**Shared rules (7.24.0)**
- **Reference**: every 7.24 training runs on Torch (no BigPurple twin inside any contrast); GPU type logged per seed. Two more
  T0 soups first, `T0tR3` (seeds 8/9/10/11) and `T0tR4` (12/13/14/15), 8 trainings, ~5.5 GPU-h. **Reference = per-clip mean
  of the four Torch T0 soups** (T0t, T0tR2, T0tR3, T0tR4); stock (BigPurple, worst member) is a descriptive row. The four-soup
  SD (3 df) is printed next to every verdict.
- **Screen**: point estimate only, arm chain <= reference - 6 (a CI clause would need ~-10 at clip SE ~5 and make the number
  meaningless; null pass ~7 %, power at a true -8 ~70 %). Replication controls the error.
- **Confirmed help**: (1) the replication soup R2 alone <= reference - 8 AND paired clip bootstrap of R2 vs the per-clip
  reference, one-sided 95 % upper < 0; the pooled R1 + R2 number is reported and never gates (R1 was selected).
  (3) mean plain of R1, R2 <= reference plain. (4) offline pooled plain of R2 <= four-soup offline mean + 1.5. Any other
  result is written "no change at a resolution of ~-10 errors", never "no effect".
- **New trainer flags** (`--syn-freeze-fe`, `--syn-freeze-enc`, `--syn-end`, `--aug-photo-wide`, `--no-aug-photo` is the
  existing default) are added by a patch script that records source and output md5; with every new flag off, a 40-update
  smoke run must reproduce the unpatched trainer's first 20 logged losses and data order exactly (as 7.22.6 / 7.23.4); with
  `--syn-end 600` the synthetic-seen count must equal 0.30 x 600 x 4 +- 5 %.
- **Job script**: `a25_t.sbatch` / `d_t.sbatch` hard-code `--updates 1000 --warmup 100 --lr 2e-5` (silent-default trap). New
  `a24x/t.sbatch` takes TRAINER, LR, UPDATES, WARMUP, EVAL_EVERY, SHARE, SYN, SYN_END, FREEZE, PHOTO with no defaults (abort
  if unset) and prints them to segments.log; new flags live only in copies `a24x/code/{usr2_ft_v1,usr2_ft_d,s3d_video}.py`.
  T0_* / Lph / T0_nophoto use the v1 copy, D arms the d copy. Gate before any arm: with flags off, seed 1, 5 updates, the
  sample order and data-rng hash equal the existing a25 run.
- **Seeds**: every seed that reaches its last update stays in the soup whatever its val65; a NaN / aborted seed is re-run
  once with the same seed; none is dropped.
- **Disk gate** (scratch 4.2 / 5.0 TB): `myquota` before each submission wave; at most 12 concurrent trainings (~23 GB
  transient each); usage kept <= 4.7 TB; per-seed best.pth of arms with no further use deleted after their soup is scored
  (never the T0t / T0tR2 / stock WiSE files or D30_1k2 seeds, which W1 needs).

**L (7.24.1)**
- **L0 (new, primary for Q1, CPU, re-scoring only, runs first)**: the same-day benefit is a *training* effect (HW2), so it is
  tested on HW2's own per-clip results (Tianyu's runs, read-only, as 7.21): g_i = errors(rc0sp)_i - errors(rh4sp)_i, seeds 1 + 7,
  WiSE 0.75 (normalised pair rc0 / rh4 secondary). For clip i in fold f: **light** p_L = d_other - d_same, d = distance of clip
  i's (brightness, contrast) (L1 definitions, z-scored over the 193) to the median of fold f's home *training* clips of the same
  day / of other days; **topic** p_T = maxF1_same - maxF1_other, token-F1 of clip i's reference against fold f's home training
  references of the same day / other days (bigram-F1 secondary). Readout: Spearman(g, p_L), Spearman(g, p_T), and each partial on
  the other, clip bootstrap 10k seed 0. **Reading**: "lighting similarity tracks the same-day gain" if rho(g, p_L) >= 0.15 with CI
  lower > 0 AND the partial on p_T keeps CI lower > 0; same rule for topic; both / either / neither reported. Day-level HW1 rows
  (5 test days, photometric distance to the train days vs HW1 gain) are descriptive. The HW2 run args are read to state whether
  its recipe had `--aug-photo` (if yes, the HW2 gain already survived global photometric aug). Limit: 2 seeds per arm, per-clip
  gains are noisy; a null is "not detected".
- **L1 reading (replaces)**: (b) uses the **within-day** Spearman (factor and outcome rank-transformed inside each day, then
  pooled), clip bootstrap CI, same sign required on >= 5 of 7 days, Holm over all factor x outcome tests; a factor is a
  candidate only if |rho_within| >= 0.20 and Holm p < 0.05. Between-day Spearman of the 7 day medians vs day chain WER is
  descriptive (n = 7). The "extreme day" clause is deleted; 10-29's rank is a descriptive number (day chosen post hoc).
  (c) := share of in-home clips outside the 1-99 % range of the *augmented* training distribution (10 simulated aug draws per
  training row through `s3d_video`'s photometric branch); descriptive, it triggers L3 only as below. L1 cannot test a
  day-level link (7 points).
- **L2 is relabelled "test-time photometric sensitivity check"** (not the Q1 primary). Changes: m_clip / s_clip use only
  non-missing frames and pixels with no out-of-frame source (a23_crop oof mask), so the black wedge on 23 % of clips does not
  set the gain. Primary view `pm` maps to `ref_real` = median of the 112 real training rows (iPhone 15 Pro live use); the
  row-weighted mix (MacBook-heavy) is `pm_all`, descriptive. ref.json records both and the shift of the median in-home clip
  under each; if `pm` shifts the median by < 5 % on both mean and SD, L2 is "not testable" (stated before any decode is read).
  Placebo `pmx` = the same per-clip maps assigned by a fixed permutation (`random.Random(20261203)`).
  Implementation: one `a23_decode.py` call per (soup, view) with a single view (`--views` is a TTA union, not separate
  decodes); the new views get the clip's `missing` mask and stats from `a24x/l/maps.json` (written by L1 with ref.json);
  missing frames stay zero; every output has its own `name=` in the chain (LM cache key).
  Decoded with the four Torch T0 soups. Unit = clip, value = sum over the four soups of (view errors - id errors); clip
  bootstrap of those per-clip sums (no soup is resampled as an independent unit).
  **"Global photometrics explain part of the 10-29 deficit"** needs all of: (a) 10-29 pooled chain falls >= 25 % with CI upper
  < 0; (b) that fall minus the fall on the other six days >= 15 percentage points; (c) the 10-29 fall under `pm` exceeds the
  fall under `pmx` by >= 10 points. **"Insensitive"** = one-sided 95 % CI of the 10-29 change excludes a 25 % fall AND the
  all-days 95 % CI lies within +-10 % of the identity total AND the two L2s views in the direction `pm` moves the in-home
  median each move pooled plain by <= 5 %. "Insensitive" means only that T0 does not react to global brightness / contrast /
  gamma shifts of in-home clips; it does not bear on the HW2 training gain (L0 does). If `pmh` and every in-range L2s view move
  plain by <= 5 %, L2 is reported as uninformative about lighting. L2s views whose resulting clip stats leave the augmented
  1-99 % range are descriptive only.
- **Positive control `T0_nophoto`** (new): T0 without `--aug-photo`, seeds 1/3/7/42, ~3 GPU-h; decoded with the L2s views. It
  is also the real-clip augmentation ablation for Q6 (screen / replicate as 7.24.0; harm = CI lower > 0). Expected: more
  sensitive to the L2s views than T0; if it is not, the sweep has no power and is reported so.
- **L3 trigger (replaces)**: (c) >= 20 % OR `pm` moves pooled plain by >= +10 % with CI lower > 0 OR L2 reads "explain".

**R (7.24.2)**: screen D30_lr - T0_lr chain <= -7 (point); confirmed = R2 contrast D30_lr(R2) - T0_lr(R2) <= -8 with one-sided
95 % upper < 0, plus plain of D30_lr R2 <= T0_lr R2 plain and offline plain <= T0_lr R2 offline + 1.5 (own-LR control). Val
LR: 2e-5 is kept unless another LR's val65 soup a0.75 WER is lower by more than the max-min of val65 WER over the four Torch
T0 soups (computed before any R decode); a switched family enters 7.24.0 as an ordinary arm vs the reference. Nothing else is
claimed about T0_lr1 / T0_lr4. a1.0 numbers (alpha-free view, since lower LR shrinks the fine-tune delta) sit next to a0.75.

**W (7.24.3)**
- **W1 relabelled "weight interpolation of the T0 and D30 recipes"** (D30_1k2 is a 30 % mixture, not a synthetic-only model,
  so this is a soup of two recipes, not SYN2REAL's task vector). It averages 8 trained members and an 8-member T0 soup is
  already ~4 chain lower (7.23.7 T0t8 85). Control = `T0t8` (equal average of T0t and T0tR2 WiSE, same chain run). Screen =
  W1 <= min(reference - 6, T0t8 - 5) (T0t8 predictions exist, `a25/runs/T0t/soup8`; no new compute); confirmation as 7.24.0
  with T0t8 in place of the reference. Replication = 0.5 T0tR2 + 0.5 D30_1k2(R2). Step 0: no D30_1k2 WiSE file exists (the
  sbatch deletes it); rebuild it from `soup/ingredients.txt` as `a23_ens.sbatch` does and require its id-view top-1 to match
  the stored D30_1k2 a0.75 predictions on >= 445 / 448 clips. The interpolation averages float tensors (incl. BN running
  stats) and copies integer tensors from T0t. The write-up
  compares with 7.23.9 T7 (output ensemble: plain better, chain worse).
- **W2 split**: `D30_fzE` (primary, the cited configuration of 2011.11564) = on synthetic forwards the visual front-end AND
  the conformer encoder run under no_grad with BatchNorm in eval mode, so synthetic clips train only the decoder and CTC head
  (`--syn-freeze-enc`); `D30_fz` = front-end only (`--syn-freeze-fe`), labelled the front-end-only variant. 4 trainings each.
  Implementation: per synthetic sample, the frozen modules are set `.eval()` and `requires_grad_(False)` before the forward
  and restored before the next sample; no `--dbn` (`assert not (dbn and freeze)`), so each W2 arm differs from D30_1k2 in the
  freeze only. With `--syn-freeze-fe` the conformer BatchNorms still see synthetic clips (as in D30_1k2); with
  `--syn-freeze-enc` they run in eval mode too.
- **W3 dose control**: W3 sees ~720 synthetic samples (0.30 x 600 x 4), between D10 (~400) and D30 (~1,200). Descriptive rows
  vs the linear interpolation of D10_1k2 and D30_1k2; if W3 passes the screen, `D18_1k2` (share 0.18, full 1,000 updates,
  4 trainings) is run and the tail is credited only if W3 - D18 <= -5 with CI upper < 0.
- **Real-clip augmentation (Q6)**: the literature pass found the published USR / Auto-AVSR / VSR-in-the-wild recipes use crop,
  flip and time masking and no photometric aug (USR App. C.5, 2303.14307 Sec. 3.3, 2202.13084 Sec. 3.6); our recipe adds
  photometric aug p 0.8. `T0_nophoto` (above) is the one real-clip augmentation arm; L3 the other direction.

**S (7.24.4)**
- **Exposure control `T0_2k1`** (new): T0 at 2,100 updates (warmup 100, decay over 2,100, seeds 1/3/7/42, ~3.5 GPU-h) = the
  real-sample exposure of share 0.30 at 3,000 updates. The Q4 primary additionally needs D30_5k_3k <= T0_2k1 chain - 5
  (descriptive if T0_2k1 is within 3 of T0_3k).
- **Stage B count and recipe**: generate ceil(3,800 / 0.876) = 4,340 items, keep the first 3,800 that pass the label check in
  frozen item order; pool `x5k_v7` = 1,051 + 3,800 = 4,851 clips (22 % X / 78 % P, reported). **Correction**: 7.24.4's
  template seed is wrong; `x_items.py` uses `random.Random(20261229)` round-robin by position (7.22.6), which stage B keeps
  (positions continue after 1,200). New `a24x/p_items.py` (reads the frozen P jsonl, own sha256) and a new chunk driver
  (`g_submit.sh` is hard-wired to X[:1200]). Cost measured only on H200 (a22_g_v7_c00-c11: 3.4-4.0 h per 100 items incl.
  retries): ~44 chunks x 3.9 h = ~170 H200-h + ~8; a100 / h100 / BigPurple unmeasured (expect 1.5-2x). Go-ahead is asked for
  up to 170 H200-h, with a report of measured h / chunk by GPU type after 10 chunks.
- **Q4 wording**: the diversity contrast D30_5k_3k - D30_1k2_3k is reported with its CI; if |point| < 11 the write-up says
  "diversity effect not resolved". Stage A's D30_1k2_3k - T0_3k is shown with the stage-B cost; a harm (CI lower > 0) is a
  reason to stop stage B.

**P (7.24.5)**
- **Which dataset was meant**: before the download or the stage-B go-ahead, Preyansh confirms with Tianyu which phone-call
  dataset the meeting meant and whether text of the patient's own calls exists (a message to Tianyu is sent only with
  Preyansh's OK). If a different dataset is named, 7.24.5 is re-frozen for it with the same prep rules before any generation.
- **Prep detail**: utterance = one ISIP transcript segment (`*-trans.text`, pause / turn based); if only word alignments are
  usable, consecutive words of one speaker cut at gaps >= 0.5 s and at the other speaker's turn. Segments > 12 words are
  dropped, not split. Normalised-text dedupe within P and against X / `x1200_v7`; at most 3 utterances per conversation;
  distinct-sentence, type and duplicate counts reported; sha256 after these steps.

**Cost (7.24.6, sacct: 35-46 min per 1,000-update training incl. eval)**: ~60 GPU-h without stage B and without
replications (8 reference trainings ~5.5, L ~3, T0_nophoto ~3, R ~11, W ~6, stage A + T0_2k1 ~28); each triggered replication
~2.7 GPU-h per 4-seed arm (R 5.5 per passing LR, S 8.3); worst case ~85 GPU-h; stage B ~178 H200-h after its two go-aheads
(dataset confirmed, cost).
**Order (replaces 7.24.6 1-3)**: (1) L0 + L1 (CPU jobs) and the 8 reference trainings + T0_nophoto; (2) L2 / L2s / pmh /
pmx decodes once the reference soups exist; R, W, stage A, T0_2k1 in waves under the disk gate; (3) one readout; replications
only from its screen verdicts; (4) P / stage B after the two go-aheads.
