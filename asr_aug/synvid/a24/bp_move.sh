#!/bin/bash
# Laptop-side helper for the BigPurple fallback (PLAN 7.13/7.14 placement note). Moves ONLY generation inputs.
#   bp_move.sh push  <torch items dir> <bp items name>   items.jsonl (paths rewritten) + its first-frame PNGs
#   bp_move.sh lora  <torch weights.safetensors> <bp name>
#   bp_move.sh pull  <bp run dir> <torch run dir>         raw/*.mp4 + settings.json back to Torch, then delete on BP
set -euo pipefail
T=/scratch/pa2753/synvid; B=/gpfs/scratch/pa2753/synvid
case $1 in
  push) ssh -o BatchMode=yes torch "cd $2 && tar cf - items.jsonl \$(python3 -c 'import json;print(\" \".join(sorted({json.loads(l)[\"first_frame\"] for l in open(\"items.jsonl\")})))' | sed 's|$2/||g')" \
        | ssh -o BatchMode=yes bigpurple "mkdir -p $B/items/$3 && cd $B/items/$3 && tar xf - && sed -i 's|$2|$B/items/$3|g' items.jsonl && ls frames | wc -l" ;;
  lora) ssh -o BatchMode=yes torch "cat $2" | ssh -o BatchMode=yes bigpurple "mkdir -p $B/lora && cat > $B/lora/$3.safetensors && ls -l $B/lora/$3.safetensors" ;;
  pull) ssh -o BatchMode=yes bigpurple "cd $2 && tar cf - raw settings.json" | ssh -o BatchMode=yes torch "mkdir -p $3 && cd $3 && tar xf - && ls raw | wc -l" \
        && ssh -o BatchMode=yes bigpurple "rm -rf $2" ;;
esac
