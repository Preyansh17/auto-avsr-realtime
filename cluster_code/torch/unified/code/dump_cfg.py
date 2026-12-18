import glob
import nemo.collections.asr as na
from omegaconf import OmegaConf
p = glob.glob("/scratch/pa2753/hf_cache/hub/models--nvidia--nemotron-labs-unified-asr-0.6b/snapshots/*/*.nemo")[0]
M = na.models.ASRModel.restore_from(p, map_location="cpu")
c = M.cfg
for k in ("train_ds", "validation_ds", "optim"):
    print("==", k); print(OmegaConf.to_yaml(c.get(k)) if c.get(k) is not None else None)
e = c.encoder
print("== encoder", {k: e.get(k) for k in ("att_context_size", "att_context_probs", "att_context_style", "conv_context_size", "n_layers")})
print("== top keys", list(c.keys()))
print("== model_defaults", {k: v for k, v in c.model_defaults.items() if k != "prompt_dictionary"})
for k in ("loss", "mcr", "unified"):
    if c.get(k) is not None: print("==", k, OmegaConf.to_container(c.get(k)))
