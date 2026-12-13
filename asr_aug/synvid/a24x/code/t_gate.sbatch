#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch/pa2753/synvid/a24x/logs/%x_%j.out
# PLAN 7.24a gate before any 7.24 arm. All runs seed 1, T0 flags, 40 updates, eval every 2 (20 logged records), trace file.
#  G1  v1: unpatched v1/code/usr2_ft_v1.py vs a24x/code/usr2_ft_v1.py (new flags off)        -> gate_cmp.py
#  G2  d : unpatched v1/code/usr2_ft_d.py  vs a24x/code/usr2_ft_d.py, D30_1k2 flags (x1200_v7, share 0.30), new flags off
#  G3  d : a24x copy, --syn-end 20: syn_seen at step 20 == at step 40 (no synthetic sample after the end)
#  G4/5  : a24x copy, --syn-share 1.0 --syn-freeze-fe / --syn-freeze-enc, 2 updates: frozen module bit-equal  -> gate_frz.py
# A mismatch in G1 / G2 losses (not traces) triggers a repeat of the reference to measure the GPU noise floor.
set -o pipefail
SV=/scratch/pa2753/synvid; D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export USR2_ROOT=$D/code/third_party/usr2_e9e9c94 DASR_SRC=$D/code/hpc/third_party/dasr_metrics
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
A=$SV/a25; C=$SV/v1/code; CX=$SV/a24x/code; PY=$SV/envs/usr2/bin/python; CK=$SV/models/usr2/vsr_huge_hr.pth; SR=$A/split
G=$SV/a24x/gate; SYN=$A/man/x1200_v7.jsonl; mkdir -p $G; nvidia-smi --query-gpu=name --format=csv,noheader | tee $G/gpu.txt
cd $USR2_ROOT
COMMON="--ckpt $CK --split-root $SR --seg longest --eval-every 2 --warmup 100 --accum 4 --lr 2e-5 --seed 1 --video-aug \
 --train-role t_s3_train --extra-train-roles t_s3ov_train t_real_all*4 --aug-speed 0.85,1.15 --aug-trunc 0.3 --aug-affine 4,3,0.05 \
 --aug-photo --val-role t_val65 --val-beam 1"
run() { local tp=$1 d=$2; shift 2; rm -rf $G/$d; mkdir -p $G/$d
  $PY $tp train $COMMON --run-dir $G/$d --trace-file $G/$d/trace.jsonl "$@" > $G/$d/out.txt 2>&1; echo "$d rc=$?"; rm -f $G/$d/best.pth; }
set -f  # keep t_real_all*4 literal
run $C/usr2_ft_v1.py  g1_ref --updates 40
run $CX/usr2_ft_v1.py g1_new --updates 40
$PY $CX/gate_cmp.py $G/g1_ref $G/g1_new > $G/g1.json || { run $C/usr2_ft_v1.py g1_rep --updates 40; $PY $CX/gate_cmp.py $G/g1_ref $G/g1_new $G/g1_rep > $G/g1.json; }
DS="--syn-jsonl $SYN --syn-share 0.30 --syn-start 0"
run $C/usr2_ft_d.py  g2_ref --updates 40 $DS
run $CX/usr2_ft_d.py g2_new --updates 40 $DS
$PY $CX/gate_cmp.py $G/g2_ref $G/g2_new > $G/g2.json || { run $C/usr2_ft_d.py g2_rep --updates 40 $DS; $PY $CX/gate_cmp.py $G/g2_ref $G/g2_new $G/g2_rep > $G/g2.json; }
run $CX/usr2_ft_d.py g3_end --updates 40 $DS --syn-end 20
$PY - $G/g3_end <<'EOF' > $G/g3.json
import json, sys
lg = [json.loads(l) for l in open(sys.argv[1] + "/train_log.jsonl") if '"step"' in l]
s = {r["step"]: r["syn_seen"] for r in lg}
print(json.dumps({"syn_seen_at_20": s.get(20), "syn_seen_at_40": s.get(40), "pass": s.get(20) is not None and s.get(20) == s.get(40) and s[20] > 0}))
EOF
for m in fe enc; do
  rm -rf $G/g_$m; mkdir -p $G/g_$m
  $PY $CX/usr2_ft_d.py train $COMMON --run-dir $G/g_$m --updates 2 --warmup 1 --syn-jsonl $SYN --syn-share 1.0 --syn-start 0 --syn-freeze-$m > $G/g_$m/out.txt 2>&1
  echo "g_$m rc=$?"; $PY $CX/gate_frz.py $CK $G/g_$m/best.pth $m > $G/g_$m.json; rm -f $G/g_$m/best.pth
done
for f in g1 g2 g3 g_fe g_enc; do echo "$f $(cat $G/$f.json)"; done | tee $G/verdict.txt
n=$(grep -c '"pass": true' $G/verdict.txt || true)
echo "a24x gate done $(date): $n / 5 pass"
[ "$n" = 5 ] || { echo "GATE FAILED"; exit 1; }
