# v5m on Torch (fused A1) - work/v5m_torch

Reproduction of v5m (public LB 0.92012, md5 02abf6e672e45b2d8b75591bc9f710fd) from the fused-A1 inputs, so later steps have a paired base.
Code copy: /scratch/pa2753/f1/repo_b (track-b 45da834). Python: /scratch/pa2753/f1/env/bin/python (-u -I). Source env: `source env.sh`.

## Result
- path_audio RATE=1 oof / holdout / build: byte-identical to output/a1_mlpe (md5 f2930a00 ho, c5efe1b6 oof, 2c539dc2 ends).
- end_stack on the three new align dirs (stack.sh): sub_v4h2_3align.csv md5 ffb672ee598d87a8103ec791db22bbf4 = v5m's, byte for byte
  (needs PATH_TARGET_DT=0.02, the pre-timing-fix path targets v5m used; stack.sh sets it by default).
- assemble + seam fix: sub_v5l.csv md5 15f62e7348bf8984cbfc9dfdcacab474 = v5m's.
- anchors: recomputed rows differ from v5m's v5m_anchor_rows_v5l.csv (514 vs 519 rows, 57 rows with other values + 5 extra in v5m).
  Final sub_v5m_torch.csv md5 20e0304688281fc9a81edf57c33022be differs from v5m in 62 seen rows only (diffstats.py).
- With ANCHOR_ROWS=repo_b/output/a1_mlpe/v5m_anchor_rows_v5l.csv, post.sh gives out_exactanchor/sub_v5m.csv = md5 02abf6e672e45b2d8b75591bc9f710fd, the target, byte for byte.

## Files
- inputs/{a1_oof.csv,a1_holdout.parquet,a1_test.csv}: copies of repo_b/output/a1_mlpe (md5 a52bed8d, c0356d11, e94afdc8).
- env.sh: common variables. align.sbatch: frame_align array (60 tasks; env SEG, QPTS, OUTD; QSTEP=2; 16 cpu / 40 GB).
- align_seg2_mlpe, align_seg1_mlpe, align_seg4_mlpe (SEG=2/1/4, QPTS unset), align_qpts_mlpe (SEG=2 QPTS=1, path-point windows fq*/pq*):
  60 csv each. align_root/align_seg{2,1,4}full are symlinks to the three plain runs (rebuild_v4e_v4j.sh layout).
- pa.sbatch: exact-footage csv (exact_footage_638.csv md5 9130428585eb97f3c71547476c74727a), path_audio -> pa/{oof_rows_v4e,ho_rows_v4e,sub_v4e_pathaudio_ends}.csv,
  v4l anchors with both speed files -> anchors/ (anchors_test.npz md5 fbebbaa8..., identical to work/anchor_v4l), anchor_speed.txt (= audio_adapt_test_speed).
- stack.sh [out_csv]: end_stack oof+holdout+test on the v5m base. chain.sbatch: stack.sh + post.sh. stack/ = outputs and log, stack/oof_perclip.csv (OOF_OUT).
- post.sh <stacker_test_csv> <out_dir>: assemble -> seam -> anchors -> merge -> seam. out_base/ = base run; out_exactanchor/ = with v5m's anchor rows.
- sub_v5m_torch.csv = out_base/sub_v5m.csv. diffstats.py [csv]: row diff vs v5m. old_nodt/: first run with PATH_TARGET_DT=0 (not v5m).
- spd_test.sbatch, anc_fresh.sbatch, spd_cands.sbatch, out_testspeed, out_fresh, out_cands: anchor diagnostics (see below).

## Commands (race over all five accounts; each script has its own #SBATCH lines, except stack.sh/post.sh which carry them as comments: wrap them)
    cd /scratch/pa2753/f1; W=work/v5m_torch
    SEG=2 OUTD=$PWD/$W/align_seg2_mlpe bash repo_b/hpc/race_submit.sh cpu $W/align.sbatch      # also SEG=1, SEG=4, SEG=2 QPTS=1 (QPTS=1 env)
    bash repo_b/hpc/race_submit.sh cpu $W/pa.sbatch                                              # path_audio + v4l anchors
    bash repo_b/hpc/race_submit.sh cpu $W/chain.sbatch                                           # stack.sh + post.sh (needs the 3 align dirs)
    # reuse: EXTRA env passes through stack.sh to end_stack.py (SIFT=, SPAN_MODE=, PATH_TARGET_DT=, ALIGN=, ITER=, ... ; OOF_OUT=<per-clip OOF csv>)
    SPAN_MODE=1 OOF_OUT=$W/x/oof.csv bash $W/stack.sh $W/x/stack.csv      # inside a 16 cpu / 64 GB job (e.g. sbatch --wrap)
    bash $W/post.sh $W/x/stack.csv $W/x/out                                # -> $W/x/out/sub_v5m.csv (also final.csv)
    ANCHOR_ROWS=repo_b/output/a1_mlpe/v5m_anchor_rows_v5l.csv bash $W/post.sh ...  # byte-exact v5m final for an unchanged stacker output
Per-clip scores: end_stack.py writes per-clip OOF only (OOF_OUT, folds); it has no holdout per-clip dump (no code change was made).
Resources seen: align 2-60 min per task (16 cpu), end_stack ~6 min, post ~3 min (anchors ~1 min with the reused npz).

## Anchor-stage deviation (what was checked)
With the identical sub_v5l.csv, the anchors npz recomputed fresh or reused is byte-identical to the original Torch one (fbebbaa8...), the speed files
audio_adapt/test_speed.npz = speed_ft/test_speed.npz (md5 108a06f9...) give 514 rows, test_speed.npz 514 other rows, adabn/sp1/xy/ho files do not match v5m either.
v5m's 519-row file was made on burst (other hardware); NCC >= 0.995 frame matches near the threshold are the likely source. Not resolvable without the burst files.
