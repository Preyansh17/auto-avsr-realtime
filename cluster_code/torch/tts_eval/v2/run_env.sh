# Sourced by every v2 sbatch script. Expects NAME and RUN_DIR in the environment
# (PAIRS optional). Only ever READS from /scratch/th3482; writes go to out_v2/ below.
PY=/scratch/pa2753/envs/nemo_asr/bin/python   # whisper_asr segfaults in pyin on the 8592+ nodes
EVAL_DIR=/scratch/pa2753/tts_eval
RUNS=${RUNS_ROOT:-/scratch/th3482/TORGO/runs}   # th3482's runs are READ-only; new runs live in /scratch/pa2753/gen_runs
OUT="$EVAL_DIR/out_v2/$NAME"

# Compute nodes have no network; models were pre-fetched on the login node.
export HF_HOME=/scratch/pa2753/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
# NOTE: do not set NUMBA_CPU_NAME=generic. It was tried as a workaround for silent worker
# crashes and it makes librosa.pyin segfault on the very first clip (tested 2026-09-20).

ARGS=(
  --real-manifest "$RUNS/$RUN_DIR/manifests/real_manifest.csv"
  --synth-metadata "$RUNS/$RUN_DIR/synthetic/metadata/*.csv"
  --references-csv "$RUNS/$RUN_DIR/manifests/references.csv"
  --title "$NAME"
)
if [ -n "${PAIRS:-}" ]; then ARGS+=(--pairs "$EVAL_DIR/$PAIRS"); fi

mkdir -p "$OUT" "$EVAL_DIR/logs"
cd "$EVAL_DIR"
