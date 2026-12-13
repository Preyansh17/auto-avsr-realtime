#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=3:00:00
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --output=/scratch/pa2753/synvid/a24x/logs/%x_%j.out
# PLAN 7.24a W1 (no training): step 0 rebuild the WiSE 0.75 of T0t (soup) and D30_1k2 (soup) from ingredients.txt; check the
# D30_1k2 rebuild (usr2_eval top-1 vs the stored D30_1k2 soup a0.75 predictions, >= 445 / 448 clips); then
# W1 = 0.5 T0t_wise + 0.5 D30_1k2_wise (primary) and lam 0.3 (descriptive), each evaluated as a25 (6 roles, n-best 20).
# Outputs a25/runs/W1/{lam50,lam30}/a0.75 (soup layout, so the readout / chain read them like any soup). env: none.
# Fix 2026-12-04 (PLAN 7.24.9): the first run (job 25474727) looped L in 05 03 and passed 0.$L = 0.05 / 0.03, so its
# a25/runs/W1/{l05,l03} are lam 0.05 / 0.03 (kept, descriptive only). Rerun writes lam50 / lam30 and a fresh step-0 check dir.
set -eo pipefail
SV=/scratch/pa2753/synvid; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export USR2_ROOT=$D/code/third_party/usr2_e9e9c94 DASR_SRC=$D/code/hpc/third_party/dasr_metrics PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
A=$SV/a25; C=$SV/v1/code; CX=$SV/a24x/code; PY=$SV/envs/usr2/bin/python; CK=$SV/models/usr2/vsr_huge_hr.pth; SR=$A/split
ROLES="a20_home a19_s3_oov a19_s3ov_test a19_s3_test a21_v34_test t_val65"; W=$A/runs/W1; mkdir -p $W/w_T0t $W/w_D30 $W/lam50 $W/lam30
nvidia-smi --query-gpu=name --format=csv,noheader | tee -a $W/gpu.txt; cd $USR2_ROOT
ev() { [ -f $2/summary.json ] || $PY $C/usr2_eval.py --ckpt $1 --backbone resnet_transformer_huge --modality v --split-root $SR --beam 10 \
         --ctc-weight 0.1 --nbest 5 --nbest-keep 20 --roles $ROLES --run-dir $2; }
[ -f $W/w_T0t/wise_a0.75.pth ] || $PY $C/usr2_ft_v1.py wise --ckpt $CK --split-root $SR --run-dir $W/w_T0t --ft $(cat $A/runs/T0t/soup/ingredients.txt) --alpha 0.75
[ -f $W/w_D30/wise_a0.75.pth ] || $PY $C/usr2_ft_v1.py wise --ckpt $CK --split-root $SR --run-dir $W/w_D30 --ft $(cat $A/runs/D30_1k2/soup/ingredients.txt) --alpha 0.75
ev $W/w_D30/wise_a0.75.pth $W/w_D30/check2
$PY - $A/runs/D30_1k2/soup/a0.75/evaluation $W/w_D30/check2/evaluation <<'PYEOF' | tee $W/step0_r2.json
import json, sys, glob, os
a, b = sys.argv[1], sys.argv[2]; n = m = 0
for f in glob.glob(b + "/*.predictions.json"):
    P = {x["rel_path"]: x["normalized_prediction"] for x in json.load(open(os.path.join(a, os.path.basename(f))))}
    for x in json.load(open(f)): n += 1; m += P.get(x["rel_path"]) == x["normalized_prediction"]
print(json.dumps({"clips": n, "top1_equal": m, "pass": n == 448 and m >= 445}))
PYEOF
grep -q '"pass": true' $W/step0_r2.json || { echo "W1 step 0 FAILED"; exit 3; }
for L in 0.5 0.3; do
  O=$W/lam${L#0.}0; [ -f $O/a0.75/summary.json ] && continue
  $PY $CX/w1_interp.py $W/w_T0t/wise_a0.75.pth $W/w_D30/wise_a0.75.pth $L $O/w.pth | tee -a $W/lam.txt
  grep -q "^lam $L:" $W/lam.txt || { echo "W1 lam mismatch ($L)"; exit 4; }
  ev $O/w.pth $O/a0.75; rm -f $O/w.pth
done
rm -f $W/w_T0t/wise_a0.75.pth $W/w_D30/wise_a0.75.pth; echo "a24x W1 done $(date)"
