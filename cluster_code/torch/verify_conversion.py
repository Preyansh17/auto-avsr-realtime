import torch
from transformers import WhisperForConditionalGeneration

hf = WhisperForConditionalGeneration.from_pretrained(
    "/scratch/pa2753/experiments/whisper_asr/whisper_largev3_specaug_3way_full_seed1/best"
)
hf_sd = hf.state_dict()

openai_ckpt = torch.load(
    "/scratch/pa2753/experiments/whisper_asr/whisper_largev3_specaug_3way_full_seed1/openai_format/large-v3-patient-ft.pt",
    map_location="cpu", weights_only=False,
)
oa_sd = openai_ckpt["model_state_dict"]

print("HF keys sample:", list(hf_sd.keys())[:5])
print("OpenAI keys sample:", list(oa_sd.keys())[:5])
print("num HF params:", len(hf_sd), "num OpenAI params:", len(oa_sd))

# Check conv1 (encoder stem) -- known unambiguous mapping
hf_conv1 = hf_sd["model.encoder.conv1.weight"]
oa_conv1 = oa_sd["encoder.conv1.weight"]
print("conv1 shapes:", hf_conv1.shape, oa_conv1.shape)
print("conv1 allclose:", torch.allclose(hf_conv1.float(), oa_conv1.float(), atol=1e-4))
print("conv1 max abs diff:", (hf_conv1.float() - oa_conv1.float()).abs().max().item())

# decoder token embedding
hf_emb = hf_sd["model.decoder.embed_tokens.weight"]
oa_emb = oa_sd["decoder.token_embedding.weight"]
print("embed shapes:", hf_emb.shape, oa_emb.shape)
print("embed allclose:", torch.allclose(hf_emb.float(), oa_emb.float(), atol=1e-4))
print("embed max abs diff:", (hf_emb.float() - oa_emb.float()).abs().max().item())

# encoder layer 0 self-attn q_proj
hf_q = hf_sd["model.encoder.layers.0.self_attn.q_proj.weight"]
oa_q = oa_sd["encoder.blocks.0.attn.query.weight"]
print("enc L0 q shapes:", hf_q.shape, oa_q.shape)
print("enc L0 q allclose:", torch.allclose(hf_q.float(), oa_q.float(), atol=1e-4))
print("enc L0 q max abs diff:", (hf_q.float() - oa_q.float()).abs().max().item())
