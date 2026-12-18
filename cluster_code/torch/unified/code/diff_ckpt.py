import sys, glob, torch
import nemo.collections.asr as nemo_asr
base = glob.glob(sys.argv[1])[0]
A = nemo_asr.models.ASRModel.restore_from(base, map_location="cpu")
B = nemo_asr.models.ASRModel.restore_from(sys.argv[2], map_location="cpu")
print("conv_norm_type", A.cfg.encoder.get("conv_norm_type"), "| att_context", A.cfg.encoder.get("att_context_size"), B.cfg.encoder.get("att_context_size"))
print("B prompt_dict", list((B.cfg.model_defaults.get("prompt_dictionary") or {}).items())[:3])
sa, sb = A.state_dict(), B.state_dict()
rows = []
for k in sa:
    if k not in sb: print("missing", k); continue
    a, b = sa[k].float(), sb[k].float()
    rows.append(((b - a).norm().item() / (a.norm().item() + 1e-8), k))
rows.sort(reverse=True)
for r in rows[:15]: print(f"{r[0]:.4f} {r[1]}")
print("median rel change", sorted(r[0] for r in rows)[len(rows)//2])
