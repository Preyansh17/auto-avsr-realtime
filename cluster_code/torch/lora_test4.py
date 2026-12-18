import torch, tarfile, tempfile, os
from omegaconf import OmegaConf, open_dict
from nemo.collections.asr.models import EncDecRNNTBPEModel
import dataclasses
LORA = "/scratch/pa2753/experiments/nemotron_asr/nemotron_lora_smoketest/nemotron_best.nemo"
out = []
try:
    conn = EncDecRNNTBPEModel._save_restore_connector.__class__()
    with tempfile.TemporaryDirectory(dir="/scratch/pa2753/.tmp") as td:
        with tarfile.open(LORA, "r:*") as t:
            t.extractall(td)
        cfgp = os.path.join(td, "model_config.yaml")
        cfg = OmegaConf.load(cfgp)
        had = "adapters" in cfg
        out.append("cfg has adapters section: %s" % had)
        if had:
            adapters_cfg = OmegaConf.to_container(cfg.adapters, resolve=True)
            out.append("adapters cfg keys: %s" % list(adapters_cfg.keys()))
            with open_dict(cfg):
                del cfg["adapters"]
            OmegaConf.save(cfg, cfgp)
        # restore with adapters stripped
        m = EncDecRNNTBPEModel.restore_from(LORA, override_config_path=cfgp, strict=False)
        out.append("restore-with-stripped-cfg OK encoder=%s" % type(m.encoder).__name__)
        m.replace_adapter_compatible_modules()
        out.append("after replace_adapter_compatible_modules encoder=%s" % type(m.encoder).__name__)
        # re-attach adapters and load their weights from the raw state dict
        from nemo.collections.common.parts.adapter_modules import LinearAdapterConfig
        _FIELDS = {f.name for f in dataclasses.fields(LinearAdapterConfig)}
        names = [k for k in adapters_cfg.keys() if not k.startswith("__") and k != "global_cfg"]
        for nm in names:
            acfg = adapters_cfg[nm]
            acfg = {k: v for k, v in acfg.items() if k in _FIELDS}
            m.add_adapter(name=nm, cfg=LinearAdapterConfig(**acfg))
        ck = [f for f in os.listdir(td) if f.endswith(".ckpt")]
        out.append("weights files in tar: %s" % ck)
        sd = torch.load(os.path.join(td, ck[0]), map_location="cpu", weights_only=False) if ck else None
        if isinstance(sd, dict) and "state_dict" in sd: sd = sd["state_dict"]
        if sd:
            ad_keys = [k for k in sd if "adapter" in k]
            missing, unexpected = m.load_state_dict(sd, strict=False)
            out.append("adapter keys in file=%d; after load: missing=%d unexpected=%d"
                       % (len(ad_keys), len(missing), len(unexpected)))
        n = sum(1 for k in m.state_dict() if "adapter" in k)
        out.append("FINAL adapter_tensors=%d enabled=%s" % (n, m.get_enabled_adapters()))
except Exception as e:
    import traceback
    out.append("FAILED %s: %s" % (type(e).__name__, str(e)[:200]))
    out.append(traceback.format_exc()[-900:])
open("/scratch/pa2753/.lora_test_result5","w").write("\n".join(out))
