#!/bin/bash
# v4j assembly from a NEW seen-rows file (the rebuilt v4h-equivalent stacker output, full 10,440-row submission csv).
# usage: make_v4j.sh <new_seen_sub.csv> <data_dir with sample_submission.csv> <out.csv>
set -euo pipefail
NEW_SEEN=$1; DATA=$2; OUT=$3
python -I assemble_v4j.py "$NEW_SEEN" exact_footage_638.csv unseen_rows_v4j.csv "$OUT" "$DATA/sample_submission.csv"
# sanity (optional): python -I src/submission.py "$OUT" "$DATA/sample_submission.csv"
