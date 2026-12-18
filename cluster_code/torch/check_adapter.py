import sys
import nemo.collections.asr as nemo_asr

ckpt = sys.argv[1] if len(sys.argv) > 1 else "/scratch/pa2753/experiments/nemotron_asr/nemotron_fullft_3way_legal_seed3/nemotron_best.nemo"
print("LOADING", ckpt)
m = nemo_asr.models.ASRModel.restore_from(ckpt, map_location="cpu")
print("MODEL_LOADED")
print("ENCODER_CLASS", type(m.encoder))
try:
    t = m.get_accepted_adapter_types()
    print("ACCEPTED_TYPES", t)
except Exception as e:
    print("ACCEPTED_TYPES_ERROR", repr(e))
if hasattr(m, "replace_adapter_compatible_modules"):
    try:
        m.replace_adapter_compatible_modules()
        print("REPLACED_OK")
        print("ENCODER_CLASS_AFTER", type(m.encoder))
        t2 = m.get_accepted_adapter_types()
        print("ACCEPTED_TYPES_AFTER", t2)
    except Exception as e:
        print("REPLACE_ERROR", repr(e))
print("DONE")
