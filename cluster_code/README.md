# cluster_code/

Code that existed only on the clusters (never committed), pulled on 2026-12-18. Files dated before 2026-12-14.

- `torch/` mirrors `/scratch/pa2753/` on Torch: synvid stage code (a21-a31, v0/v1, t2m, glsft, phase3b, shared `code/`),
  asr_aug audit/prefix/revoice scripts, higgs_ft evaluation and correctness checks, higgs_gen / tts_eval / pb_eval,
  F1 analysis (`f1/work`), summer one-off eval/convert/check scripts (top level), and small torgo/stack/tta/nemo_lr/n3 bits.
- `bigpurple/` mirrors `/gpfs/scratch/pa2753/` on BigPurple: synvid job scripts and patched training code.

Left out: package caches, envs, third-party clones (NeMo copies, pathbench, Tianyu's repo copies), data folders,
generated outputs, the separate LFP project (`lfp_cond`) and temporary debugging folders.
Paths inside these scripts point at the cluster layout; they are a record, not runnable from the repo.
