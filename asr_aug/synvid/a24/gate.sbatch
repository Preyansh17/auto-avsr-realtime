#!/bin/bash
#SBATCH --job-name=a24_gate
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=4:00:00
#SBATCH --output=/scratch/pa2753/synvid/a24/logs/%x_%j.out
# A24 LTX-2.5 zero-shot gate run (PLAN.md 7.3 S4/S5/K*): same steps as a21/a21_gate.sbatch (GEN=ltx), with the seed pair,
# items dir and output dir as parameters. Env: A21_ITEMS (items dir), A21_G (output dir), SEED (first seed; failures retry
# with SEED+1), LTX_EXTRA (extra ltx CLI args), A21_PROMPT_PREFIX, GATE_PY (generator script; default a24/code/ltx_run.py,
# which reads PIPE / A21_SIDE / A21_FPS / A21_NEG / ... knobs, see its docstring). Resumable.
set -euo pipefail
SV=/scratch/pa2753/synvid; C=$SV/a21/code; G=$A21_G; PY=$SV/envs/usr2/bin/python; S=${SEED:-1}
D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
export C_INCLUDE_PATH=$SV/envs/uvpython/cpython-3.12.15-linux-x86_64-gnu/include/python3.12${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}
export PYTHONNOUSERSITE=1 HF_HOME=/scratch/pa2753/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 A21_ITEMS A21_G
mkdir -p $G/npz $G/logs
cp $A21_ITEMS/prep.json $G/ 2>/dev/null || true
GP=${GATE_PY:-$SV/a24/code/ltx_run.py}
gen() { (cd $SV/ext/LTX-2 && LTX_EXTRA="--offload cpu --max-batch-size 4 ${LTX_EXTRA:-}" $SV/envs/ltx/bin/python $GP "$@"); }
check() { /scratch/pa2753/envs/nemo_asr/bin/python $C/a21_check.py $G; }
gen --seed $S; check
gen --seed $((S + 1)) --retry; check
$PY $C/a21_post.py $G manifest
for i in 0 1 2 3; do
  $SV/envs/devcrop/bin/python $D/code/ondevice_reference/devcrop.py --reference $SV/v18check/ref \
    --recipe $D/code/hpc/third_party/server_ref_0298/SERVER_RECIPE.json \
    --task-model $D/code/third_party/usr2_e9e9c94/preprocessing/face_landmarker.task \
    --manifest $G/devcrop_manifest.jsonl --out $G/npz --shard $i --nshards 4 > $G/logs/devcrop_$i.log 2>&1 &
done
wait
$PY $C/a21_post.py $G rows
(cd $SV/code/usr2 && $PY $SV/code/judge.py --rows $G/g5/a/rows.jsonl --ckpt $SV/models/usr2/vsr_huge_hr.pth --backbone huge --out $G/g5/a/judge.jsonl)
# NOSCORE=1 (PLAN 7.14 S100 training clips): no real reference for these sentences, so stop after the judge
[ -n "${NOSCORE:-}" ] && { echo "NOSCORE: g4 score / verdict skipped"; exit 0; }
(cd $SV/t2m2/code && T2M2_G4=$G/g5 $PY g4.py score)
$PY $C/a21_post.py $G verdict
