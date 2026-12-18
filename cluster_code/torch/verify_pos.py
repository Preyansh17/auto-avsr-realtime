import torch
from transformers import WhisperForConditionalGeneration

hf = WhisperForConditionalGeneration.from_pretrained(
    "/scratch/pa2753/experiments/whisper_asr/whisper_largev3_specaug_3way_full_seed1/best"
)
hf_sd = hf.state_dict()
oa_ckpt = torch.load(
    "/scratch/pa2753/experiments/whisper_asr/whisper_largev3_specaug_3way_full_seed1/openai_format/large-v3-patient-ft.pt",
    map_location="cpu", weights_only=False,
)
oa_sd = oa_ckpt["model_state_dict"]

hf_pos = hf_sd["model.encoder.embed_positions.weight"]
oa_pos = oa_sd["encoder.positional_embedding"]
print("encoder pos emb shapes:", hf_pos.shape, oa_pos.shape)
print("encoder pos emb allclose (atol=1e-3):", torch.allclose(hf_pos.float(), oa_pos.float(), atol=1e-3))
print("encoder pos emb max abs diff:", (hf_pos.float() - oa_pos.float()).abs().max().item())
print("HF pos emb[0,:5]:", hf_pos[0,:5].tolist())
print("OA pos emb[0,:5]:", oa_pos[0,:5].tolist())

hf_dpos = hf_sd["model.decoder.embed_positions.weight"]
oa_dpos = oa_sd["decoder.positional_embedding"]
print("decoder pos emb shapes:", hf_dpos.shape, oa_dpos.shape)
print("decoder pos emb allclose (atol=1e-3):", torch.allclose(hf_dpos.float(), oa_dpos.float(), atol=1e-3))
print("decoder pos emb max abs diff:", (hf_dpos.float() - oa_dpos.float()).abs().max().item())

# Also check ln_post (final encoder layernorm) and conv2
for hf_k, oa_k in [
    ("model.encoder.layer_norm.weight", "encoder.ln_post.weight"),
    ("model.encoder.layer_norm.bias", "encoder.ln_post.bias"),
    ("model.encoder.conv2.weight", "encoder.conv2.weight"),
]:
    if hf_k in hf_sd and oa_k in oa_sd:
        d = (hf_sd[hf_k].float() - oa_sd[oa_k].float()).abs().max().item()
        print(f"{hf_k} vs {oa_k}: max abs diff = {d}")
    else:
        print(f"MISSING: {hf_k} in hf_sd={hf_k in hf_sd}, {oa_k} in oa_sd={oa_k in oa_sd}")
