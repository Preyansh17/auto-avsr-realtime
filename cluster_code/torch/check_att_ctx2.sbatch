#!/bin/bash
#SBATCH --job-name=check_att_ctx2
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
for ac in [[70,13],[70,6],[70,1],[70,0]]:
    e.setup_streaming_params(att_context_size=ac, left_chunks=2)
    cfg = e.streaming_cfg
    print(f\"MARKER att_context={ac} -> chunk_size={cfg.chunk_size} shift_size={cfg.shift_size} pre_encode_cache_size={cfg.pre_encode_cache_size} valid_out_len={cfg.valid_out_len}\")
"
