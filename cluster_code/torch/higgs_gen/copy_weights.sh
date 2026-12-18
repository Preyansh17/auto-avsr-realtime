#!/bin/bash
# READ from th3482 cache, WRITE to mine. cp -a keeps the HF blobs/snapshots symlink layout.
set -euo pipefail
SRC=/scratch/th3482/TORGO/cache/hf/hub
DST=/scratch/pa2753/hf_cache/hub
mkdir -p $DST
for m in models--bosonai--higgs-audio-v2-generation-3B-base models--bosonai--higgs-audio-v2-tokenizer; do
  [ -d $DST/$m ] || cp -a $SRC/$m $DST/
  echo copied $m
done
echo COPY_DONE
