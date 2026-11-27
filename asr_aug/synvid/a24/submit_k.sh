#!/bin/bash
# A24 submit S4 (moved), S5 and K1-K10 (PLAN.md 7.8). Run on the Torch login node from /scratch/pa2753/synvid/a24.
set -euo pipefail
SV=/scratch/pa2753/synvid; A=$SV/a24; I=$A/items; ACC=${ACC:-torch_pr_39_general}; PART=${PART:-l40s_public,h200_public}
M=$SV/models
sub() {  # name outdir items time "ENV=.. ENV=.."
  local n=$1 g=$2 it=$3 t=$4; shift 4
  # env values may contain commas (A21_NEG), so pass them through the environment, not --export=
  local j; j=$(env A21_ITEMS=$it A21_G=$A/$g "$@" sbatch --parsable --job-name=a24_$n --account=$ACC --partition=$PART \
     --time=$t --export=ALL $A/code/gate.sbatch)
  echo "a24_$n $j $ACC $PART $(date +%F) A21_ITEMS=$it A21_G=$A/$g $*" | cut -c1-400 | tee -a $A/jobs.txt
}
G=$SV/a21/gate; LG=GATE_PY=$SV/a21/code/ltx_gate.py
sub s4_seed3 s4/seed3 $G 4:00:00 SEED=3 $LG
sub s4_seed5 s4/seed5 $G 4:00:00 SEED=5 $LG
sub s4_iphone s4/iphone $SV/a21/gate_iphone 4:00:00 SEED=1 $LG
for v in artic detail minimal; do sub s5_$v s5/$v $I/$v 4:00:00; done
sub k1a k/k1a $G 6:00:00 PIPE=one
sub k1b k/k1b $G 12:00:00 A21_SIDE=1536 A21_DOWNSCALE=768
sub k1c k/k1c $G 10:00:00 PIPE=hq
sub k2 k/k2 $G 4:00:00 "A21_NEG=$(cat $I/k2_neg.txt)"
sub k3 k/k3 $G 4:00:00 "A21_AUTO_DUR=1 10"
sub k4 k/k4 $G 4:00:00 A21_FPS=24
sub k5cfg2 k/k5cfg2 $G 4:00:00 "LTX_EXTRA=--video-cfg-guidance-scale 2.0"
sub k5cfg4 k/k5cfg4 $G 4:00:00 "LTX_EXTRA=--video-cfg-guidance-scale 4.0"
sub k5stg0 k/k5stg0 $G 4:00:00 "LTX_EXTRA=--video-stg-guidance-scale 0"
sub k5resc045 k/k5resc045 $G 4:00:00 "LTX_EXTRA=--video-rescale-scale 0.45"
sub k6 k/k6 $G 4:00:00 A21_IMAGE_CRF=0
sub k7s03 k/k7s03 $I/guide0.3 4:00:00
sub k7s06 k/k7s06 $I/guide0.6 4:00:00
sub k8hi k/k8hi $G 4:00:00 "LTX_EXTRA=--a2v-guidance-scale 5.0 --v2a-guidance-scale 5.0"
sub k8lo k/k8lo $G 4:00:00 "LTX_EXTRA=--a2v-guidance-scale 1.5 --v2a-guidance-scale 1.5"
sub k9s05 k/k9s05 $G 4:00:00 A21_DLORA_STRENGTH=0.5
sub k9s075 k/k9s075 $G 4:00:00 A21_DLORA_STRENGTH=0.75
sub k10 k/k10 $G 5:00:00 "LTX_EXTRA=--enhance-prompt --prompt-enhancer-gemma-root $M/gemma-4-E2B-it"
