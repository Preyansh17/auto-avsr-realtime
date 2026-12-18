import json, glob, collections
refs=json.load(open("/scratch/pa2753/gen_runs/_refs/refs.json"))
known={v["audio_path"]:k for k,v in refs.items() if isinstance(v,dict) and "audio_path" in v}
seen=collections.defaultdict(set)
for f in sorted(glob.glob("/scratch/pa2753/gen_runs/plan*.json")):
    for u in json.load(open(f))["units"]: seen[u["ref_wav"]].add(u["variant"].split("_s")[0] if False else u["variant"])
for w,vs in seen.items(): print("%-60s %-16s %s"%(w, known.get(w,"*** NOT IN refs.json ***"), sorted(vs)[:4]))
