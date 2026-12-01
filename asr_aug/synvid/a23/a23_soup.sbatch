#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=2:00:00
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --output=/scratch/pa2753/synvid/a23/logs/%x_%j.out
# A23 (PLAN 7.23) step 0: build the T0 soup (uniform of seeds 1,3,7,42 + WiSE alpha 0.75 with released USR2), keep it, and check that
# a23_decode.py (--views id --bn stock) reproduces the existing T0 soup predictions clip by clip (counts only; the a25 predictions
# were decoded on BigPurple A100, so a few beam flips from GPU numerics are tolerated: exit 1 above 3 mismatching clips in total).
# Needs the four T0 seed checkpoints on Torch ($A/runs/T0/seed*/best.pth; T0 was trained on BigPurple, copy them first, see below).
# usage: sbatch -J a23_soup a23_soup.sbatch   (use an 80 GB GPU: a100/h100/h200; on 44 GB cards the OOM ladder may change decodes)
set -eo pipefail
SV=/scratch/pa2753/synvid; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export USR2_ROOT=$D/code/third_party/usr2_e9e9c94 DASR_SRC=$D/code/hpc/third_party/dasr_metrics V1_CODE=$SV/v1/code
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1  # no .pyc next to the (read-only for us) th3482 sources
A=$SV/a25; A23=$SV/a23; PY=$SV/envs/usr2/bin/python; SR=$A/split; CK=$A23/t0soup/wise_a0.75.pth
HOME_M=/scratch/th3482/Dysarthric_ASR/data/patients/splits/semg3_rcv_20261109_v1/roles/dc_home_all.jsonl
ROLES="a20_home a19_s3_oov a19_s3ov_test a19_s3_test a21_v34_test t_val65"
nvidia-smi --query-gpu=name --format=csv,noheader; cd $USR2_ROOT
mkdir -p $A23/t0soup $A23/runs; FT=""
if [ ! -f $CK ]; then
  for s in 1 3 7 42; do
    [ -f $A/runs/T0/seed$s/best.pth ] || { echo "missing T0 seed $s checkpoint on Torch (trained on BigPurple: /gpfs/scratch/pa2753/synvid/a25/runs/T0/seed$s/best.pth, 3.78 GB); copy it first"; exit 2; }
    FT="$FT $A/runs/T0/seed$s/best.pth"
  done
  B=$A23/t0soup/_build_$SLURM_JOB_ID; rm -rf $B  # build in a temp dir and rename, so a pre-empted job never leaves a truncated soup
  $PY $SV/v1/code/usr2_ft_v1.py wise --ckpt $SV/models/usr2/vsr_huge_hr.pth --split-root $SR --run-dir $B --ft $FT --alpha 0.75
  mv $B/wise_a0.75.pth $CK; rm -rf $B
fi
[ -f $CK ] || { echo "soup not built"; exit 2; }
$PY $A23/code/a23_decode.py --ckpt $CK --split-root $SR --roles $ROLES --run-dir $A23/runs/stock --beam 10 --ctc-weight 0.1 \
  --nbest 5 --nbest-keep 20 --views id --bn stock --home-manifest $HOME_M
$PY - <<PYEOF
import json, sys
bad = 0; lenbad = 0; en = eo = 0
for r in "$ROLES".split():
    n = json.load(open("$A23/runs/stock/evaluation/%s.predictions.json" % r))
    o = {x["rel_path"]: x for x in json.load(open("$A/runs/T0/soup/a0.75/evaluation/%s.predictions.json" % r))}
    m = sum(1 for x in n if x["rel_path"] in o and o[x["rel_path"]]["normalized_prediction"] == x["normalized_prediction"])
    nb = sum(1 for x in n if x["rel_path"] in o and o[x["rel_path"]]["nbest"] == x["nbest"])
    e1, e2 = sum(x["edit_distance"] for x in n), sum(x["edit_distance"] for x in o.values()); en += e1; eo += e2
    print(r, "clips", len(n), "match", m, "nbest_identical", nb, "plain_errors", e1, "old_errors", e2, flush=True)
    bad += len(n) - m; lenbad += abs(len(n) - len(o))
print("TOTAL mismatching clips", bad, "length diffs", lenbad, "plain_errors", en, "old_errors", eo, flush=True)
sys.exit(1 if (lenbad or bad > 3 or abs(en - eo) > 3) else 0)
PYEOF
echo "a23 soup done $(date)"
