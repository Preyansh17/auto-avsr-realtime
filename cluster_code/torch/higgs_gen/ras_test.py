import json, sys, hashlib
sys.path.insert(0, "/scratch/pa2753/higgs_gen")
import gen_higgs as g
c = g.Client("bosonai/higgs-audio-v2-generation-3B-base")
base = {"temperature":1.0,"top_k":50,"top_p":0.95,"max_new_tokens":2048}
refs = json.load(open("/scratch/pa2753/gen_runs/_refs/refs.json"))["stitch5"]
texts = ["My signature is on it.", "We are on schedule now.", "The judge did not get your point in the case."]
cfgs = {"off": (None, 2), "default(7,2)": (7, 2), "aggressive(50,1)": (50, 1), "very(200,1)": (200, 1)}
for t in texts:
    out = {}
    for name, (w, r) in cfgs.items():
        p = {**base, "ras_win_len": w, "ras_win_max_num_repeat": r}
        path = "/tmp/rasdbg_%s.wav" % name.split("(")[0]
        c.generate(t, refs["audio_path"], refs["transcript"], path, 777, p, "Generate audio following instruction")
        out[name] = hashlib.md5(open(path, "rb").read()).hexdigest()[:10]
    print("TEXT", t[:30], out, flush=True)
    same_default = out["off"] == out["default(7,2)"]; same_aggr = out["off"] == out["aggressive(50,1)"]
    print("   off==default:", same_default, "  off==aggressive:", same_aggr, "  off==very:", out["off"] == out["very(200,1)"], flush=True)
