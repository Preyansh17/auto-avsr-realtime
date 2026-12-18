import tarfile, io, os
import nemo.collections.asr as nemo_asr

LORA = "/scratch/pa2753/experiments/nemotron_asr/nemotron_lora_smoketest/nemotron_best.nemo"
GOOD = "/scratch/pa2753/experiments/nemotron_asr/nemotron_fullft_epochs210_splitv1merged_seed1_speedperturb/nemotron_best.nemo"
out = []

def target_of(p):
    try:
        with tarfile.open(p, "r:*") as t:
            n = [m for m in t.getnames() if m.endswith("model_config.yaml")]
            if not n: return "(no model_config.yaml)"
            f = t.extractfile(n[0]).read().decode()
            for line in f.splitlines():
                if line.strip().startswith("target:"): return line.strip()
            return "(no target: key)"
    except Exception as e:
        return "ERR %s: %s" % (type(e).__name__, str(e)[:120])

for label, p in (("LORA", LORA), ("GOOD", GOOD)):
    out.append("%s target -> %s" % (label, target_of(p)))

for label, p in (("GOOD", GOOD), ("LORA", LORA)):
    try:
        m = nemo_asr.models.ASRModel.restore_from(p)
        n = sum(1 for k in m.state_dict() if "adapter" in k)
        try: ad = m.get_enabled_adapters()
        except Exception as e: ad = "ERR:%s" % type(e).__name__
        out.append("%s restore OK model=%s encoder=%s adapter_tensors=%d enabled=%s"
                   % (label, type(m).__name__, type(m.encoder).__name__, n, ad))
        del m
    except Exception as e:
        out.append("%s restore FAILED %s: %s" % (label, type(e).__name__, str(e)[:220]))

open("/scratch/pa2753/.lora_test_result2","w").write("\n".join(out))
