# common environment for the v5m-on-Torch chain (source me). Work dir: /scratch/pa2753/f1/work/v5m_torch
export R=/scratch/pa2753/f1
export W=$R/work/v5m_torch
export ROOT=$R REPO=$R/repo_b DATA=$R/data PY=$R/env/bin/python THUMBS=$R/work/thumbs_u8
export SPEED_FOLDS=$R/preds/audio_speed/speed_folds.npz SPEED_TEST=$R/preds/audio_speed/test_speed.npz
export A1_OOF=$W/inputs/a1_oof.csv A1_HO=$W/inputs/a1_holdout.parquet A1_TEST=$W/inputs/a1_test.csv
export ALIGN_ROOT=$W/align_root                       # symlinks align_seg{2,1,4}full -> ../align_seg{2,1,4}_mlpe
export OVERLAP_DETECT=$R/preds/end_stack/overlap_detect.csv
export EXACT_CSV=$W/exact_footage_638.csv             # derived from v4j + overlap_detect (md5 9130428585eb97f3c71547476c74727a)
export V4M=$R/preds/sub/sub_v4m_anchor.csv V4L=$R/preds/sub/sub_v4l_seam.csv   # v4l seam file = sub_v4l_rate_lagc_seam.csv (md5 4084128f...)
export A=$R/preds/audio_speed
