#!/usr/bin/env bash
# Re-run analysis/end_stack.py (copy, patched only to dump the holdout rows it already computes) -> holdout stacker rows. Reads only; writes under testside/.
set -euo pipefail
R=/scratch/pa2753/f1; W=$R/work/lb_attr/testside; PY=$R/env/bin/python
mkdir -p $W/repo2/analysis; cp -r $R/repo/src $W/repo2/; cp -r $R/repo/splits $W/repo2/
python3 - <<'PYEOF'
import re
s = open("/scratch/pa2753/f1/repo/analysis/end_stack.py").read()
marker = "if TEST_ROWS:\n    sub = pd.read_csv(TEST_ROWS)"
assert marker in s
add = '''_new = apply(ho, ms_.predict(Fh), me_.predict(Fh), BEST_A)
if PATH:
    _new = apply_path(_new, mp_.predict(pfeats(Fh, ho)), BEST_A)
_new.reset_index().to_csv(os.environ["HO_DUMP"], index=False, float_format="%.6f")
print("dumped holdout stacker rows", os.environ["HO_DUMP"], flush=True)

'''
open("/scratch/pa2753/f1/work/lb_attr/testside/repo2/analysis/end_stack.py", "w").write(s.replace(marker, add + marker))
PYEOF
AL=$R/preds/align_seg2full:$R/preds/align_seg1full:$R/preds/align_seg4full
run() { # tag oofrows horows
  (cd $W/repo2 && env -u NOISE_TR -u NOISE -u ALIGN_KS -u RATE OMP_NUM_THREADS=8 ITER=600 LR=0.03 LEAF=63 AUD=0 FIT=1 PATH_STACK=1 BEST_A=1.0 ALIGN="$AL" A=1.0 \
    HO_DUMP=$W/ho_stack_$1.csv $PY -u -I analysis/end_stack.py $R/data $2 $R/preds/audio_speed/speed_folds.npz $3 $R/preds/audio_speed/test_speed.npz) > $W/stack_$1.log 2>&1
}
run v4h $R/preds/end_stack/oof_rows_v4e.csv $R/preds/end_stack/ho_rows_v4e.csv &
run v4r $R/preds/end_stack/oof_rows_v4r.csv $R/preds/end_stack/ho_rows_v4r1.csv &
wait
