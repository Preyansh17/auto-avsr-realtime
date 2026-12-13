#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=4:00:00
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --output=/scratch/pa2753/synvid/a24x/logs/%x_%j.out
# PLAN 7.24a L2 / L2s / pmx / pmh decodes of one soup: rebuild its WiSE 0.75 from ingredients.txt (as a23_ens.sbatch), then one
# a24x_decode.py call per view (single view, --maps a24x/l/maps.json). Restart-safe (existing predictions are kept).
# env ARM, NAME (soup dir a25/runs/$ARM/$NAME), VIEWS (space-separated; default = the full T0 set below).
set -eo pipefail
SV=/scratch/pa2753/synvid; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export USR2_ROOT=$D/code/third_party/usr2_e9e9c94 DASR_SRC=$D/code/hpc/third_party/dasr_metrics PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
A=$SV/a25; C=$SV/v1/code; CX=$SV/a24x/code; PY=$SV/envs/usr2/bin/python; CK=$SV/models/usr2/vsr_huge_hr.pth; SR=$A/split
ARM=${ARM:?}; NAME=${NAME:?}; S=$A/runs/$ARM/$NAME; O=$SV/a24x/l2/${ARM}_$NAME; MAPS=$SV/a24x/l/maps.json; mkdir -p $O
[ -f $MAPS ] || { echo "no maps.json (run l1.py stats first)"; exit 2; }
VIEWS=${VIEWS:-"id pm pm_all pmx pmh b-24 b-12 b+12 b+24 c0.75 c0.87 c1.15 c1.30 g0.70 g1.42"}
OFF="a19_s3_oov a19_s3_test a19_s3ov_test a21_v34_test t_val65"
nvidia-smi --query-gpu=name --format=csv,noheader | tee -a $O/gpu.txt; cd $USR2_ROOT
[ -f $O/wise_a0.75.pth ] || $PY $C/usr2_ft_v1.py wise --ckpt $CK --split-root $SR --run-dir $O --ft $(cat $S/ingredients.txt) --alpha 0.75
for v in $VIEWS; do
  case $v in id|pm) RO="a20_home $OFF";; pmh) RO="$OFF";; *) RO="a20_home";; esac
  $PY $CX/a24x_decode.py --ckpt $O/wise_a0.75.pth --split-root $SR --roles $RO --run-dir $O/$v --views $v --bn stock \
    --maps $MAPS --beam 10 --ctc-weight 0.1 --nbest 5 --nbest-keep 20
done
# WiSE rebuild check: id top-1 vs the soup's stored a0.75 predictions (usr2_eval), every role
$PY - $S/a0.75/evaluation $O/id/evaluation <<'EOF' | tee $O/rebuild_check.json
import json, sys, glob, os
a, b = sys.argv[1], sys.argv[2]; n = m = 0
for f in glob.glob(b + "/*.predictions.json"):
    g = os.path.join(a, os.path.basename(f))
    if not os.path.exists(g): continue
    P = {x["rel_path"]: x["normalized_prediction"] for x in json.load(open(g))}
    for x in json.load(open(f)): n += 1; m += P.get(x["rel_path"]) == x["normalized_prediction"]
print(json.dumps({"clips": n, "top1_equal": m}))
EOF
rm -f $O/wise_a0.75.pth; echo "a24x L2 $ARM $NAME done $(date)"
