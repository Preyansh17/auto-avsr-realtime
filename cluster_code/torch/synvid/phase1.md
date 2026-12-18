# semg3 synthetic video — Phase 1 (tools), status 2026-11-06: BLOCKED at 1.1 (install permission)

Amendments A1–A8 appended to the local plan file (section 9).

## Done
- 1.1 (part): usr2 cloned to /scratch/pa2753/synvid/code/usr2, commit e9e9c94e8d827efbb28e9a4b9d5d2d97a583b129
  (2026-09-09). Requirements: pytorch-lightning, hydra-core, omegaconf, opencv, torchmetrics, numpy, tqdm, av, mediapipe.
- No existing env has ibug face_detection / face_alignment, or a torchvision + hydra + lightning stack for usr2
  (checked /scratch/pa2753/envs/*; th3482's env dirs are permission-denied to us).
- Env build script written, NOT run: /scratch/pa2753/synvid/code/build_env_usr2.sbatch (CPU job, ~1 h):
  conda env python 3.10 + torch 2.4.1 cu121 + usr2 deps (no mediapipe) + ibug face_detection/face_alignment
  (GitHub hhj1897, RetinaFace Resnet50 weights from HF public-data/ibug-face-detection) + gdown of the
  high-resource Large (1XDNLfZM...) and Huge (1LzFOTYu...) VSR checkpoints into models/usr2/.
- 1.2 (draft, untested): /scratch/pa2753/synvid/code/judge.py (repo copy asr_aug/synvid/judge.py, untracked).
  Feeding = usr2 demo.py after its own cropping: BGR->RGB, /255, CenterCrop 88, torchvision Grayscale,
  Normalize(0.421, 0.165), video-only encoder, BatchBeamSearch beam 40 ctc 0.1; score_shared norm; resumable JSONL.
  Tianyu's crops are 96x96 COLOUR mp4, 25 fps, frame counts = role frame_count (checked on s3ov_test row 1).
- 1.5 licences (read before any download):
  - LatentSync code: Apache-2.0. LatentSync-1.6 weights (HF ByteDance/LatentSync-1.6): metadata "openrail++"
    (CreativeML Open RAIL++-M family: commercial use allowed, but with use-based restrictions attached to the
    weights and outputs). Card has no licence text, no gate. Bundles whisper tiny.pt. -> flag for D1.
  - KeySync code: Apache-2.0 (LICENCE file). Weights (HF toninio19/keysync): metadata apache-2.0, empty card, no gate.
    Depends on Stability generative-models code, WavLM/HuBERT features (licences not stated on the pages).
  - No page states non-commercial, research-only, or train-on-outputs clauses.

## Blocked
Installing packages / cloning third-party code / downloading checkpoints was refused by this Mac session's
auto-mode permission classifier ("Code from External"). Not worked around. Steps 1.1 env, 1.3, 1.4, 1.5 installs
and smoke tests all wait on it.

## Not done
1.1 env + checkpoints, 1.3 sanity check, judge on s3_train / s3ov_train, 1.4 crop pipeline + FAN active span,
1.5 installs and smoke tests. No GPU or CPU job submitted.

## Update 20:50 EST: setup jobs written, waiting for Preyansh to run them (or allow ssh torch installs)
All in /scratch/pa2753/synvid/code/, commands in SUBMIT.md (account torch_pr_39_general, partition cs, CPU only):
- build_env_usr2.sbatch: ibug pinned face_detection db2a4e8, face_alignment 9cf5494.
- build_env_keysync.sbatch: code 5e2503b, HF weights c26cc46; py3.11, torch 2.4.1 cu121, req --no-deps,
  omegaconf/antlr fix; dlib built with /scratch/pa2753/envs/toolchain (gcc, cmake).
- build_env_latentsync.sbatch: code a229c39, HF weights c42c7e6 (openrail++); py3.10.13, torch 2.5.1 cu121;
  apt libgl1 step skipped. Drop if KeySync only.
- fetch_text.sbatch: openslr 11 librispeech-lm-norm.txt.gz -> data/.
Generator facts for the smoke tests: LatentSync 1.6 inference about 18 GB VRAM, stage2_512.yaml, 25 fps / 16 kHz input.
KeySync: scripts/infer_raw.sh, 512 px resize, HuBERT audio embeddings, 25 fps / 16 kHz input.

## Decision D1 (2026-11-06, Preyansh via the project coordinator): both generators
LatentSync 1.6 (openrail++ weights) is OK for this internal research use. Keep build_env_latentsync in the set;
gate both LatentSync 1.6 and KeySync in Phase 3.

## Phase 1 result (2026-11-06, final)
- 1.1 env usr2 OK (torch 2.4.1 cu121; six and av<14 added after the first GPU run). Checkpoints vsr_huge_hr.pth, vsr_large_hr.pth.
- 1.2 judge.py (beam 40, ctc 0.1).
- 1.3 sanity check, s3ov_test (53 clips, 341 words), zero-shot: Huge 18.77% (pass, within 3 pp of 17.1), Large 51.03%. Judge = Huge.
  Huge on all of s3_train (240): pooled 8.13%, mean 0.0828, mean capped 0.0828, p95 0.4014, WER-0 share 0.725.
  Huge on all of s3ov_train (262): pooled 20.74%, mean 0.2253, mean capped 0.2217, p95 0.9937, WER-0 share 0.492.
  -> judge filter (full pool) frozen at per-clip WER <= 0.9937; gate readability bar = 0.2217 + 0.15 = 0.3717.
- 1.4 crop match, 20 s3_train clips: frames equal 20/20, mean abs pixel diff 0.33 (max 0.73) of 255, judge WER 9.73% on both (0.0 pp). Pass.
  All 240 cropped, 240 ok, 0 clips with a missing face. FAN inner-lip stats (s3_train, n=240, thr in p1/thr.json):
  lead-in median 0.16 s (p10 0.00, p90 0.56); tail median 0.80 s (p10 0.64, p90 1.08); active span median 2.24 s (p10 1.68, p90 2.72);
  active sec/word median 0.385 (p10 0.303, p90 0.505).
- 1.5 smoke (template p005_112044, Higgs no-reference clip "I am ready today", 0.96 s):
  LatentSync 1.6: 110 s wall incl. model load, peak 17.3 GB, output 1920x1080 25 fps 26 frames.
  KeySync: 132 s wall incl. model load, peak 24.1 GB, output 512x512 25 fps 14 frames (whole frame resized to 512 -> pilot uses a 1080x1080 face-centred cut; frame count to be checked on the pilot). Fixes: face-alignment added to env; WavLM path patched to pretrained_models/checkpoints.
