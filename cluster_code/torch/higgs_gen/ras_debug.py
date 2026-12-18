import json, sys, copy
sys.path.insert(0, "/scratch/pa2753/higgs_gen")
import gen_higgs as g
import torch
c = g.Client("bosonai/higgs-audio-v2-generation-3B-base")
M = type(c.model)
orig = M._prepare_generation_config
def spy(self, generation_config, **kw):
    gc, mk = orig(self, generation_config, **kw)
    print("INSIDE generate: hasattr ras_win_len =", hasattr(gc, "ras_win_len"), "value =", getattr(gc, "ras_win_len", "MISSING"),
          "| ras_win_max_num_repeat =", getattr(gc, "ras_win_max_num_repeat", "MISSING"), "| passed-in had:", getattr(generation_config, "ras_win_len", "MISSING"), flush=True)
    return gc, mk
M._prepare_generation_config = spy
P = {"temperature":1.0,"top_k":50,"top_p":0.95,"max_new_tokens":2048,"ras_win_len":7,"ras_win_max_num_repeat":2}
refs = json.load(open("/scratch/pa2753/gen_runs/_refs/refs.json"))["median1"]
c.generate("My signature is on it.", refs["audio_path"], refs["transcript"], "/tmp/ras_dbg_a.wav", 123, P, "Generate audio following instruction")
print("model.generation_config has ras_win_len:", hasattr(c.model.generation_config, "ras_win_len"))
