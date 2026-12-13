"""PLAN 7.24a gate for --syn-freeze-fe / --syn-freeze-enc: a smoke run with --syn-share 1.0 (every sample synthetic) must
leave the frozen module bit-identical to the released checkpoint (weights AND BatchNorm buffers), while the rest of the
model moved. usage: python gate_frz.py <released ckpt> <best.pth> fe|enc ; prints json, exit 1 on failure.
"""
import json
import sys

import torch

ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
if any(k.startswith("_orig_mod.") for k in ck):
    ck = {k.replace("_orig_mod.", "", 1): v for k, v in ck.items()}
if any(k.startswith("model.backbone.") for k in ck):
    ck = {k.replace("model.backbone.", "", 1): v for k, v in ck.items() if k.startswith("model.backbone.")}
ft = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
mode = sys.argv[3]
frozen_pre = "encoder.frontend_v." if mode == "fe" else "encoder."
assert set(ck) == set(ft)
same = lambda k: torch.equal(ck[k], ft[k])
fz = [k for k in ck if k.startswith(frozen_pre)]
moved_frozen = [k for k in fz if not same(k)]
groups = {"decoder.": [], "ctc_v.": [], "encoder.encoders.": []}
for g in groups:
    ks = [k for k in ck if k.startswith(g) and ck[k].is_floating_point()]
    groups[g] = sum(not same(k) for k in ks), len(ks)
ok = not moved_frozen and groups["decoder."][0] > 0 and groups["ctc_v."][0] > 0
if mode == "fe":
    ok = ok and groups["encoder.encoders."][0] > 0  # conformer blocks still train on synthetic clips
else:
    ok = ok and groups["encoder.encoders."][0] == 0
print(json.dumps({"mode": mode, "frozen_tensors": len(fz), "frozen_changed": moved_frozen[:5], "n_frozen_changed": len(moved_frozen),
                  "changed_of_float_tensors": {g: list(v) for g, v in groups.items()}, "pass": ok}))
sys.exit(0 if ok else 1)
