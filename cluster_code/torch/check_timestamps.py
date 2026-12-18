import json
import sys
import torch
import nemo.collections.asr as nemo_asr
from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer
from omegaconf import open_dict

ckpt = "/scratch/pa2753/experiments/nemotron_asr/nemotron_fullft_3way_legal_seed3/nemotron_best.nemo"
manifest = "/scratch/pa2753/experiments/nemotron_asr/nemotron_fullft_3way_legal_seed3/test_manifest.jsonl"

model = nemo_asr.models.ASRModel.restore_from(ckpt, map_location="cuda")
model.eval()
model = model.cuda()

with open_dict(model.cfg):
    model.cfg.decoding.greedy.use_cuda_graph_decoder = False
    model.cfg.decoding.greedy.compute_timestamps = True
    model.cfg.decoding.compute_timestamps = True
model.change_decoding_strategy(model.cfg.decoding)

print("subsampling_factor", model.encoder.subsampling_factor)
print("window_stride", model.cfg.preprocessor.window_stride)

item = json.loads(open(manifest).readline())
path = item["audio_filepath"]
print("REF", item["text"])

streaming_buffer = CacheAwareStreamingAudioBuffer(model=model, online_normalization=False)
streaming_buffer.append_audio_file(path, stream_id=-1)
cache_last_channel, cache_last_time, cache_last_channel_len = model.encoder.get_initial_cache_state(batch_size=1)
previous_hypotheses = None
pred_out_stream = None
cfg = model.encoder.streaming_cfg
device = next(model.parameters()).device

for step_num, (chunk_audio, chunk_lengths) in enumerate(streaming_buffer):
    with torch.inference_mode():
        (
            pred_out_stream,
            transcribed_texts,
            cache_last_channel,
            cache_last_time,
            cache_last_channel_len,
            previous_hypotheses,
        ) = model.conformer_stream_step(
            processed_signal=chunk_audio.to(device),
            processed_signal_length=chunk_lengths.to(device),
            cache_last_channel=cache_last_channel,
            cache_last_time=cache_last_time,
            cache_last_channel_len=cache_last_channel_len,
            keep_all_outputs=streaming_buffer.is_buffer_empty(),
            previous_hypotheses=previous_hypotheses,
            previous_pred_out=pred_out_stream,
            drop_extra_pre_encoded=cfg.drop_extra_pre_encoded if step_num != 0 else 0,
            return_transcription=True,
        )
    hyp = transcribed_texts[0]
    print(f"--- step {step_num} ---")
    print("type", type(hyp))
    print("text", getattr(hyp, "text", hyp))
    ts = getattr(hyp, "timestamp", None)
    print("timestamp type", type(ts))
    if isinstance(ts, dict):
        print("timestamp keys", ts.keys())
        if "word" in ts:
            print("word entries", ts["word"])
        # WORKAROUND: compute_timestamps=True turns hyp.timestamp into a dict,
        # but conformer_stream_step's carried-state merge_() on the NEXT chunk
        # calls self.timestamp.extend(other.timestamp), which only works on a
        # list -- crashes with AttributeError: 'dict' object has no attribute
        # 'extend'. Since previous_hypotheses IS this same object (aliased,
        # not copied) fed straight back into the next conformer_stream_step
        # call, restore the raw list form before it re-enters the merge path.
        hyp.timestamp = ts["timestep"]
    else:
        print("timestamp raw", ts)
print("DONE")
