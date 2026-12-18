# PathBench runtime: nemo_asr python (torch 2.12, works on the 8592+ nodes) plus an isolated
# site dir for the extras, so the shared nemo_asr env is left untouched.
export PB_PY=/scratch/pa2753/envs/nemo_asr/bin/python
export PB_SITE=/scratch/pa2753/pb_site
export PYTHONPATH=$PB_SITE:/scratch/pa2753/pathbench${PYTHONPATH:+:$PYTHONPATH}
export PHONEMIZER_ESPEAK_LIBRARY=$PB_SITE/espeakng_loader/libespeak-ng.so
export ESPEAK_DATA_PATH=$PB_SITE/espeakng_loader/espeak-ng-data
export HF_HOME=/scratch/pa2753/hf_cache
