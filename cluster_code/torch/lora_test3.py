import nemo.collections.asr as nemo_asr
from nemo.collections.asr.models import EncDecRNNTBPEModel
LORA = "/scratch/pa2753/experiments/nemotron_asr/nemotron_lora_smoketest/nemotron_best.nemo"
out = []

# hypothesis: restoring via the CONCRETE class bypasses the failed dispatch
try:
    m = EncDecRNNTBPEModel.restore_from(LORA)
    n = sum(1 for k in m.state_dict() if "adapter" in k)
    try: ad = m.get_enabled_adapters()
    except Exception as e: ad = "ERR:%s" % type(e).__name__
    out.append("CONCRETE restore OK model=%s encoder=%s adapter_tensors=%d enabled=%s"
               % (type(m).__name__, type(m.encoder).__name__, n, ad))
    # does it actually run?
    try:
        r = m.transcribe(["/scratch/pa2753/experiments/nemotron_asr/nemotron_lora_smoketest/train_manifest.jsonl"], batch_size=1)
        out.append("transcribe smoke: unexpected-ok")
    except Exception as e:
        out.append("transcribe smoke skipped (%s)" % type(e).__name__)
except Exception as e:
    import traceback
    out.append("CONCRETE restore FAILED %s: %s" % (type(e).__name__, str(e)[:250]))
    out.append(traceback.format_exc()[-900:])
open("/scratch/pa2753/.lora_test_result3","w").write("\n".join(out))
