import sys, json
sys.path.insert(0, "/scratch/pa2753/higgs_ft")
import numpy as np, librosa
import higgs_ft_lib as L
S = "/scratch/pa2753/higgs_ft/scratch_splits_leakage"
d = json.load(open(S + "/refs_rerun/refs_ft.json"))
for key in ("ft_stitch5", "lowpitch5", "median1"):
    r = d["refs"][key]
    paths = r["source_audio_paths"]
    mine = L.stitch_waves([L.load_wave(p) for p in paths])
    ref = librosa.load(r["audio_path"], sr=24000, mono=True)[0]
    n = min(len(mine), len(ref))
    print(key, "len mine/ref", len(mine), len(ref), "max abs diff", float(np.max(np.abs(mine[:n] - ref[:n]))))
