"""A20 prep: R training role (pool s3+s3ov+real, real x4, minus v0_val), S items (300 random leak-checked DailyDialog
sentences), in-home eval role, split root. Run with /scratch/pa2753/envs/idx2/bin/python from /scratch/pa2753/synvid/t2m2/code."""
import glob, json, os, random, sys
sys.path.insert(0, "/scratch/pa2753/synvid/t2m2/code"); sys.path.insert(0, "/scratch/pa2753/synvid/a19/code")
from phonemize import item, norm
SV = "/scratch/pa2753/synvid"; O = f"{SV}/a20"; TH = "/scratch/th3482/Dysarthric_ASR/data/patients"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
os.makedirs(f"{O}/split/roles", exist_ok=True); os.makedirs(f"{O}/S", exist_ok=True)
val_ids = {r["id"] for r in jl(f"{SV}/v0/split/roles/v0_val.jsonl")}
pool = [r for r in jl(f"{SV}/t2m2/pool/pool.jsonl") if r["src"] in ("s3", "s3ov", "real") and r["id"] not in val_ids and not r.get("drop")]
rows, uniq = [], {}
for r in pool:
    npz = f"{SV}/t2m2/crops/npz/{r['id']}.npz"
    assert os.path.exists(npz), npz
    base = dict(take_id=r["id"], domain=r["src"], raw_sentence=r["transcript"], transcript=r["transcript"], norm=r["norm"], video_path=npz)
    rep = 4 if r["src"] == "real" else 1
    for k in range(rep):
        i = r["id"] if k == 0 else f"{r['id']}__x{k}"
        rows.append(dict(id=i, rel_path=i + ".npz", **base)); 
    uniq[r["src"]] = uniq.get(r["src"], 0) + 1
open(f"{O}/split/roles/a20_R_train.jsonl", "w").write("".join(json.dumps(x) + "\n" for x in rows))
n_real = sum(uniq.values()); n_s = min(300, n_real // 2)
# leak block set (same rule as a18_select)
txt = lambda r: [r.get(k) for k in ("raw_sentence", "transcript", "norm", "text") if isinstance(r.get(k), str)]
block = set()
files = glob.glob(f"{TH}/splits/*/roles/*.jsonl") + [f"{SV}/v0/split/roles/v0_T.jsonl", f"{SV}/v0/split/roles/v0_val.jsonl", f"{SV}/t2m2/pool/pool.jsonl"]
for f in files:
    try: rs = jl(f)
    except Exception as e: print("skip", f, e); continue
    for r in rs:
        for t in txt(r): block |= {t.strip().lower(), " ".join(norm(t))}
cand, seen = [], set()
for r in jl(f"{SV}/t2m2/text/dd_pool.jsonl"):
    ws = norm(r["norm"]); t = " ".join(ws)
    if not (3 <= len(ws) <= 10) or t in seen: continue
    seen.add(t)
    if t in block or r["text"].strip().lower() in block: continue
    cand.append(t)
random.Random(20261120).shuffle(cand); pick = cand[:n_s]
with open(f"{O}/S/items.jsonl", "w") as f:
    for j, t in enumerate(pick): f.write(json.dumps(item(f"a20_{j:04d}", t)) + "\n")
# in-home eval role (193 clips, devcrop npz readable to pa2753)
import pool as P
home = []
for x in jl(f"{TH}/splits/semg3_rcv_20261109_v1/roles/dc_home_all.jsonl"):
    assert os.access(x["video_path"], os.R_OK), x["video_path"]
    home.append(dict(id=x["take_id"], take_id=x["take_id"], rel_path=x["take_id"] + ".npz", domain="inhome", raw_sentence=x["raw_sentence"],
                     transcript=x["transcript"], norm=P.normalize(x["transcript"]), video_path=x["video_path"]))
open(f"{O}/split/roles/a20_home.jsonl", "w").write("".join(json.dumps(x) + "\n" for x in home))
for src in (f"{SV}/v0/split/roles/v0_val.jsonl", *glob.glob(f"{SV}/a19/split/roles/a19_*.jsonl")):
    dst = f"{O}/split/roles/{os.path.basename(src)}"
    if not os.path.exists(dst): os.symlink(src, dst)
os.system(f"ln -sf {SV}/v0/split/W.txt {O}/split/W.txt")
rep = dict(unique_real_by_src=uniq, unique_real=n_real, train_rows=len(rows), S_clips=len(pick), dd_candidates=len(cand), block_texts=len(block),
           home_clips=len(home), home_words=sum(len(h["norm"].split()) for h in home))
json.dump(rep, open(f"{O}/prep_report.json", "w"), indent=1); print(json.dumps(rep))
