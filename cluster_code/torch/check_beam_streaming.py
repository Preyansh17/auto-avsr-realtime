import json
import sys
import torch
import nemo.collections.asr as nemo_asr
from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer
from omegaconf import open_dict

ckpt = "/scratch/pa2753/experiments/nemotron_asr/nemotron_fullft_epochs60_legal_seed2/nemotron_best.nemo"
manifest = "/scratch/pa2753/experiments/nemotron_asr/nemotron_fullft_epochs60_legal_seed2/test_manifest.jsonl"

model = nemo_asr.models.ASRModel.restore_from(ckpt, map_location="cuda")
model.eval()
model = model.cuda()

with open_dict(model.cfg):
    model.cfg.decoding.strategy = "malsd_batch"
    model.cfg.decoding.beam.beam_size = 8
    model.cfg.decoding.beam.return_best_hypothesis = True
model.change_decoding_strategy(model.cfg.decoding)
print("DECODING_STRATEGY_SET_OK")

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
    print(f"--- step {step_num} --- text={getattr(hyp, 'text', hyp)!r}")
print("DONE_ALL_STEPS_OK")
