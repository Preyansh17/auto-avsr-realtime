# Tianyu's semg3 deliverable v1.8 (read-only inspection, 2026-11-06)

Path: /scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105/ (5.6 GB, read-only, assembled
2026-11-05 for pa2753 from the v1.8 phone delivery of 2026-10-28). Nothing copied, nothing run, nothing written there.

## 1. Tree (sizes)
| dir | size | content |
|---|---|---|
| README.md, SHA256SUMS.txt | 13 KB, 33 KB | English summary; sha256 of every file |
| model/ | 3.6 GB | semg3_usr2_F1_a075_20261027.pth (USR 2.0 Huge, visual only, fp32, 1169 tensors, sha256 53297d12...), ingredients.txt (4 seed best.pth paths) |
| lm/ | 2.1 GB | Qwen2.5-0.5B-q8_0.gguf (recommended), Qwen2.5-1.5B-q8_0.gguf |
| config/ | 5 KB | semg3_phone_chain_v1.8.json (full chain settings) |
| code/third_party/usr2_e9e9c94 | 22 MB | USR 2.0 model code (same commit as our clone) |
| code/hpc/train_snapshot_849ef5f | 60 KB | usr2_ft.py (training), usr2_eval.py, s3d_video.py, devcrop.py, code_sha256.txt |
| code/hpc/sbatch | 30 KB | s3d_ft, s3d_ft_bp(_v3), s3d_soup(_bp), s3d_eval, s3d_lm*, s3d_parity, s3d_ttars, devcrop(2), s3d_bnd(_bp), s3d_devdec |
| code/hpc/tools_patients_{latest,056952f,290d35a} | 0.5 MB | later tools: split builders, scoring, LM rescoring, **lipgen_*.py (lip-video generation)**, crop_mouth_videos.py |
| code/hpc/env | 4 KB | pip freeze: usr2_v1, devcrop_v1, qc_venv |
| code/hpc/third_party | 3.2 MB | dasr_metrics (text normaliser), server_ref_0298 (phone-recipe server code tarball + SERVER_RECIPE.json) |
| code/ondevice_reference | 64 KB | devcrop.py, LM rescoring, options, word fusion, alternatives, adaptive post-roll references |
| splits/s3deliver_v2/roles | 0.8 MB | 16 role JSONLs (dc_* = phone-front-end crops): s3_train 240, s3ov_train 262, s3_val 30, s3ov_val 35, val65, s3_test 30, s3_oov 50, s3ov_test 53, rainbow 6, real_all 117 + 3 CV folds |
| metrics/, parity/, validation/ | 3.5 MB | comparison tables, per-sentence LM vectors, phone-port check tools + expected outputs |
| docs_zh/ | 61 KB | README.zh.md, RECOMMENDATIONS_v1.8.zh.md, CHANGES.md (most complete description) |
| advice/ | 69 KB | two literature surveys (brain-to-text, speech BCI) |

## 2. The model
- **USR 2.0 Huge, visual only (lip reading), offline** (full-utterance attention; beam 10, CTC weight 0.1). Not streaming.
  The training code supports streaming (`--stream-chunk/--stream-left/--stream-right` block attention masks), but this
  model was not trained that way.
- **Recipe "usr2_F1_a075_devcrop_real4_augall_soup4_v1"**: full fine-tune from usr2_huge_highres.pth; 1000 updates, 4 clips
  per update (accum 4), lr 2e-5, warmup 100, bf16, longest-segment crop; "augall" = Auto-AVSR video aug (random crop 88 +
  time mask) + affine jitter (roll 4 deg, shift 3 px, scale 5 %) + photometric + speed 0.85-1.15 + end trim <= 0.3 s;
  best checkpoint on val65 (s3_val 30 + s3ov_val 35); seeds 7, 1, 42, 3 uniformly averaged, then theta = 0.75 soup + 0.25 base.
- **Training data**: s3 train 240 + s3ov train 262 + 117 real phone clips from one conversation day (x4 per epoch), all
  re-cropped with the **phone front end (MediaPipe, devcrop_v1)**. **No old semg1 video.** So it is NOT Table A
  (s3_train + old semg1, alpha 0.75) and not exactly "both sets": it is both sets + real phone clips, on MediaPipe crops.
- **Reported numbers (HPC replica of the phone chain, project normaliser):**
  | set | v1.8 chain (model + Qwen LM) | model alone | previous phone model API v4 |
  |---|---|---|---|
  | s3ov_test (test53) | WER 5.78, exact 79.2 % | WER 6.07, exact 77.4 % | 10.69 |
  | OOV50 | WER 2.63, exact 92.0 % | — | 4.82 |
  | real phone clips (117, 3-fold CV proxy, 5 seeds) | WER 4.99, exact 85.5 % | — | 11.68 |
  Caveats in the README: LM context x lambda picked on the real clips; real clips from one day; HPC replica matches the
  phone's first choice on 78 % of clips.
  These are a different recipe and front end from the Table A bars in our plan (OOV50 4.24, s3ov_test 6.7), so not directly
  comparable to them.

## 3. Training code: yes
- Entry point `code/hpc/train_snapshot_849ef5f/usr2_ft.py` (commit 849ef5fd05b1), modes `train`, `wise` (soup + alpha
  interpolation), `check-seg`. Options include full FT / LoRA / freeze, extra train roles or JSONLs, all aug flags, AV
  modality, streaming masks, exact resume every N minutes.
- semg3 recipe: `code/hpc/sbatch/s3d_ft.sbatch`:
  `usr2_ft.py train --ckpt usr2_huge_highres.pth --split-root splits/s3deliver_v1 --seg longest --updates 1000 --eval-every 100
   --warmup 100 --accum 4 --lr 2e-5 --seed $SEED --video-aug --train-role dc_s3_train --extra-train-roles dc_s3ov_train $TARGS
   --val-role dc_val65`, then `usr2_eval.py` (beam 10, CTC 0.1) at alpha 1.0 and `usr2_ft.py wise --alpha 0.75`.
  The real-clip and augall extras come through TARGS (not spelled out in the sbatch; in docs_zh). Soup: `s3d_soup.sbatch`
  (`usr2_ft.py wise --ft seed1 seed3 seed42 seed7 --alpha 0.75`, also alpha 1.0).
- Role files are in splits/s3deliver_v2/roles, but their `video_path`s point to
  /scratch/th3482/Dysarthric_ASR/data/patients/derived/devcrop_v1/*.npz, which is **permission-denied to us** (as are the
  seed checkpoints under Dysarthric_ASR/runs/s3deliver). To train with this code we must re-create the crops ourselves.

## 4. Crop preprocessing
- `preprocess_session.py` is **not** in the package.
- `tools_patients_latest/crop_mouth_videos.py` is: "the same preparation code as the patient sessions" = RetinaFace via
  `AVSRDataLoader(modality="video", detector="retinaface", convert_gray=False)` + `save_vid_aud_txt(video_fps=25)`. That is
  exactly what our step 1.4 rebuild (`crop_pipeline.py`) does, so the rebuild target is confirmed. It says it runs in the
  "auto_avsr overlay environment".
- The deliverable model itself was trained on a **different front end**: `devcrop.py` (phone replica) = PyAV decode, causal
  25 Hz sampling, MediaPipe FaceLandmarker 0.10.21 image mode at long side 640 px, 28-point USR2 mapping, causal EMA 0.8,
  LMEDS partial affine to the mean face (256), 96x96 mouth box in gray (RGB . [0.2989, 0.587, 0.114]), missing face = zero
  crop; output .npz (gray96, aperture per frame, landmarks). Needs mediapipe 0.10.21 + the included server_ref_0298 tarball
  and SERVER_RECIPE.json (plus face_landmarker.task, which ships in usr2).
  Difference from our rebuild: MediaPipe vs RetinaFace+FAN, causal EMA vs centred 12-frame window, gray vs colour mp4.

## 5. Environment
- usr2_v1: Python 3.12.15, torch 2.4.1+cu121, torchvision 0.19.1, torchaudio 2.4.1, pytorch-lightning 2.4.0, hydra-core 1.3.2,
  omegaconf 2.3.0, sentencepiece 0.2.2, av 19.0.1, numpy 2.5.2, opencv 5.0. (Tianyu's env itself is not shared.)
- devcrop_v1: mediapipe 0.10.21, numpy 1.26.4, opencv-contrib 4.11.
- Load check `tools/check_load.py`: **CPU, no GPU** (builds USR 2.0 Huge, strict load; recorded output "missing 0 unexpected
  0"). `usr2_eval.py` needs CUDA. Our planned usr2 env (py3.10, torch 2.4.1 cu121) is compatible apart from the Python version.

## 6. Licensing, sharing, data
- README privacy rule: no patient video, crops or audio included; manifests/results contain reference sentences and Torch
  paths. "Keep everything on the cluster; do not upload the model, the texts or the results to external services." Patient
  referred to only as semg3.
- Third-party: USR 2.0 code MIT; Qwen2.5-0.5B Apache-2.0 (gguf via llama.cpp); LatentSync / MuseTalk / VideoReTalking named
  in the lipgen tools (MuseTalk "MIT code + weights").
- Not verified by Tianyu: the phone build installed 2026-11-05 (semg3 build 65fc3b2e) was not inspected from HPC.

## 7. Directly relevant to the synthetic-video plan (surprising)
Tianyu already ran a lip-video generation program for semg3 ("goal 4"), scripts in tools_patients_latest:
- `lipgen_pilot.py`: LatentSync 1.6 (same commit a229c39 as ours), 20 val+test sentences, semg3 full-face 25 fps reference of a
  different (train) sentence, healthy F5-TTS driving audio. Evaluation only.
- `lipgen_v2.py`: driving-audio variants f5 / f5_stretch (time-stretched to semg3's speech span) / own_v4 (semg3's own
  near-voiceless audio: lip-reading WER 98 %).
- `lipgen_v3.py`: Higgs v2 drives (semg2 voice, semg3 voice, healthy F5 reference voice) and motion-interpolated slow-down.
- `lipgen_ft.py`: **LatentSync fine-tuned on the 240 s3_train videos** (round 2 "ft2": F5 healthy speech retimed to semg3's
  word timing as the audio track). Docstring of lipgen_newsent.py: best generator "ft2 checkpoint-3000", driven by F5 at
  semg3's speaking rate, **lip-reading WER 33.6 % on the 20-sentence pilot**.
- `lipgen_musetalk.py` (MuseTalk 1.5) and `lipgen_vrt.py` (VideoReTalking) as other generators.
- `lipgen_newsent.py`: generated videos of NEW sentences (3-10 words, public text pool, leak-filtered against all recorded
  semg sentences) as extra lip-reading TRAINING data ("goal 4 -> goal 1"), timing from s3 train medians.
No results of the training-data use are in the package; the 33.6 % pilot figure is the only number. The generated videos,
the pilot outputs and the ft2 checkpoint are not included and their dirs are not readable to us.
