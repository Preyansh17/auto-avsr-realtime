#!/bin/bash
#SBATCH --job-name=check_att_ctx
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16GB
#SBATCH --gres=gpu:1
#SBATCH --partition=l40s_public
#SBATCH --time=0:15:00
#SBATCH --output=/scratch/pa2753/auto-avsr/output/%x_%j.out
#SBATCH --account=torch_pr_39_tandon_advanced
export TMPDIR=/scratch/pa2753/.tmp
export PYTHONNOUSERSITE=1
/scratch/pa2753/envs/nemo_asr/bin/python -u -c "
import nemo.collections.asr as nemo_asr
m = nemo_asr.models.ASRModel.restore_from(\"/scratch/pa2753/experiments/nemotron_asr/nemotron_fullft_3way_legal_seed3/nemotron_best.nemo\", map_location=\"cpu\")
e = m.encoder
print(\"MARKER att_context_size:\", e.att_context_size)
print(\"MARKER att_context_style:\", e.att_context_style)
print(\"MARKER subsampling_factor:\", e.subsampling_factor)
print(\"MARKER sampling_frames:\", e.pre_encode.get_sampling_frames() if hasattr(e.pre_encode, \"get_sampling_frames\") else None)
print(\"MARKER window_stride:\", m.cfg.preprocessor.window_stride)
if hasattr(e, \"set_default_att_context_size\"):
    print(\"MARKER has set_default_att_context_size\")
print(\"MARKER att_context_size_all (list of supported):\", getattr(e, \"att_context_size_all\", None))
for cs in [1,2,3,6,10,20]:
    e.setup_streaming_params(chunk_size=cs, left_chunks=2)
    print(f\"MARKER chunk_size_arg={cs} -> streaming_cfg.chunk_size={e.streaming_cfg.chunk_size} shift={e.streaming_cfg.shift_size}\")
"
