#!/bin/bash
#SBATCH --job-name=a21_gate
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=5:00:00
#SBATCH --output=/scratch/pa2753/synvid/a21/logs/%x_%j.out
# A21 gate G5 for one generator: GEN=ltx|mova (text-driven) or ltx_a2v|wan_s2v (audio-driven, a21/drive audio, seed 1 only). Generate seed 1 for the 30 heldout sentences, whisper label
# check, seed 2 for the failures, check again, devcrop (phone front end), judge (USR 2.0 Huge, beam 40), G4 score, verdict.
# Resumable: finished clips, checks, crops and judge rows are skipped. LIMIT=n generates only n clips (smoke).
# SET=S100: step-3 screen clips instead (a21/S100gen items, out a21/<GEN>_s100, ends with manifest a21/man/<GEN>.jsonl).
set -euo pipefail
SV=/scratch/pa2753/synvid; C=$SV/a21/code; G=$SV/a21/$GEN; PY=$SV/envs/usr2/bin/python
# A21_G (env) overrides the output dir, e.g. step 6 LoRA runs (GEN=ltx, A21_G=a21/ltx_lora, LTX_EXTRA with --lora)
[ -n "${A21_G:-}" ] && G=$A21_G && export A21_G
if [ "${SET:-gate}" = S100 ]; then export A21_ITEMS=$SV/a21/S100gen A21_G=${A21_G:-$SV/a21/${GEN}_s100}; G=$A21_G; fi
D=/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105
# triton compiles small C helpers at run time and needs Python.h; the system Python 3.12 has no headers, so use those of
# uv's standalone CPython 3.12 (same minor version)
export C_INCLUDE_PATH=$SV/envs/uvpython/cpython-3.12.15-linux-x86_64-gnu/include/python3.12${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}
export PYTHONNOUSERSITE=1 HF_HOME=/scratch/pa2753/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p $G/npz $G/logs
[ -f $SV/a21/gate/items.jsonl ] || $PY $C/a21_gate_prep.py
[ "${SET:-gate}" != S100 ] || [ -f $SV/a21/S100gen/items.jsonl ] || $PY $C/a21_gate_prep.py S100
if [ "$GEN" = ltx_a2v ] && [ ! -s $SV/a21/drive/drive.jsonl ]; then  # step 10 driving audio (Higgs, 2 attempts, exact match)
  DP=/scratch/pa2753/envs/nemo_asr/bin/python
  for att in 1 2; do PYTHONPATH=/scratch/pa2753/higgs_site HF_HUB_OFFLINE=1 $DP $C/a21_drive.py gen $att; $DP $C/a21_drive.py check; done
  $DP $C/a21_drive.py align; $DP $C/a21_drive.py final
fi
gen() {
  if [ "$GEN" = wan_s2v ]; then
    (cd $SV/ext/Wan2.2 && $SV/envs/wan/bin/python $C/wan_gate.py "$@" ${LIMIT:+--limit $LIMIT})
  elif [ "$GEN" = ltx_a2v ]; then
    (cd $SV/ext/LTX-2 && LTX_EXTRA="${LTX_EXTRA---offload cpu --max-batch-size 4}" $SV/envs/ltx/bin/python $C/ltx_a2v_gate.py "$@" ${LIMIT:+--limit $LIMIT})
  elif [ "$GEN" = ltx ]; then
    # all weights on the GPU (dev + distilled-fused transformer + text encoder) exceed 140 GB: keep them in CPU RAM and stream
    (cd $SV/ext/LTX-2 && LTX_EXTRA="${LTX_EXTRA---offload cpu --max-batch-size 4}" $SV/envs/ltx/bin/python $C/ltx_gate.py "$@" ${LIMIT:+--limit $LIMIT})
  else
    (cd $SV/ext/MOVA && $SV/envs/mova/bin/torchrun --nproc_per_node=1 $C/mova_gate.py "$@" ${LIMIT:+--limit $LIMIT})
  fi
}
check() { /scratch/pa2753/envs/nemo_asr/bin/python $C/a21_check.py $G; }
gen --seed 1; check
[ -n "${LIMIT:-}" ] || [ "$GEN" = ltx_a2v ] || [ "$GEN" = wan_s2v ] || { gen --seed 2 --retry; check; }
$PY $C/a21_post.py $G manifest
N=$(wc -l < $G/devcrop_manifest.jsonl)
if [ "$N" -gt 0 ]; then
  for i in 0 1 2 3; do
    $SV/envs/devcrop/bin/python $D/code/ondevice_reference/devcrop.py --reference $SV/v18check/ref \
      --recipe $D/code/hpc/third_party/server_ref_0298/SERVER_RECIPE.json \
      --task-model $D/code/third_party/usr2_e9e9c94/preprocessing/face_landmarker.task \
      --manifest $G/devcrop_manifest.jsonl --out $G/npz --shard $i --nshards 4 > $G/logs/devcrop_$i.log 2>&1 &
  done
  wait
fi
if [ "${SET:-gate}" = S100 ]; then $PY $C/a21_post.py $G train ${A21_ARM:-$GEN}; exit 0; fi  # A21_ARM: manifest name (e.g. ltxL)
$PY $C/a21_post.py $G rows
[ -s $G/g5/a/rows.jsonl ] || { echo "no label-verified clip with a crop: gate fails on yield"; exit 0; }
(cd $SV/code/usr2 && $PY $SV/code/judge.py --rows $G/g5/a/rows.jsonl --ckpt $SV/models/usr2/vsr_huge_hr.pth --backbone huge --out $G/g5/a/judge.jsonl)
(cd $SV/t2m2/code && T2M2_G4=$G/g5 $PY g4.py score)
$PY $C/a21_post.py $G verdict
