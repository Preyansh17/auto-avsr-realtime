import nemo.collections.asr as nemo_asr
out = []
p = "/scratch/pa2753/experiments/nemotron_asr/nemotron_lora_smoketest/nemotron_best.nemo"
try:
    m = nemo_asr.models.ASRModel.restore_from(p)
    out.append("RESTORE_OK model=%s encoder=%s" % (type(m).__name__, type(m.encoder).__name__))
    try:
        ad = m.get_enabled_adapters()
        out.append("adapters_enabled=%s" % ad)
    except Exception as e:
        out.append("get_enabled_adapters FAILED: %s: %s" % (type(e).__name__, str(e)[:150]))
    n = sum(1 for k in m.state_dict() if "adapter" in k)
    out.append("adapter_tensors_in_state_dict=%d" % n)
except Exception as e:
    import traceback
    out.append("RESTORE_FAILED %s: %s" % (type(e).__name__, str(e)[:300]))
    out.append(traceback.format_exc()[-1200:])
open("/scratch/pa2753/.lora_test_result","w").write("\n".join(out))
