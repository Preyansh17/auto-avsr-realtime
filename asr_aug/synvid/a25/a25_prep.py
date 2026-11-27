"""A25 (PLAN 7.18): Tianyu v1.8 split for every arm. CPU, usr2 env, run as a CPU job (not the login node).
Writes a25/split/roles:
  t_s3_train (240), t_s3ov_train (262), t_real_all (117 minus clips without a crop) = Tianyu's dc_s3_train / dc_s3ov_train /
  dc_real_all, same rows and order, video_path -> our re-crops (t2m2/crops/npz, same devcrop.py front end; his crop files are
  not readable to us).  t_val65 = dc_s3_val + dc_s3ov_val (65) -> a25/crops/npz (devcrop job, manifest written here).
  Eval roles copied from a20/split/roles: a20_home (in-home 193), a19_s3_oov (OOV50), a19_s3ov_test (test53), a19_s3_test (30),
  a21_v34_test (57).
Manifests a25/man (extra training rows, x1):
  v4s100  = a21/man/v4s100.jsonl (97 synthetic clips, V4 generator)
  tr97    = random.Random(20261209).sample(eligible v3.4 real phone clips, 97)
  trall   = all eligible v3.4 real phone clips
  eligible = t2m2 pool rows src v34 whose normalised text is not in any eval / val role, not in the T training text, one clip
  per text.
Checks: no extra-row text in eval / val texts. usage: a25_prep.py"""
import glob, json, os, random, shutil, sys
from pathlib import Path
sys.path.insert(0, "/scratch/pa2753/synvid/t2m2/code")
from phonemize import norm  # same text normaliser as a21_prep / dose_prep (contractions, numbers expanded)

SV = Path("/scratch/pa2753/synvid"); A = SV / "a25"; TR = "/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105/splits/s3deliver_v2/roles"
CROP = SV / "t2m2/crops/npz"; RAW_S3 = "/scratch/th3482/Dysarthric_ASR/data/patients/semg3/sessions/2026-10-15_w50s350/raw"
RAW_S3OV = "/scratch/th3482/Dysarthric_ASR/data/patients/semg3/sessions/2026-10-22_openvocab-v3.3/processed/v1/_normalized_25p"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
wl = lambda p, rows: Path(p).write_text("".join(json.dumps(r) + "\n" for r in rows))
tn = lambda t: " ".join(norm(t))
(A / "split/roles").mkdir(parents=True, exist_ok=True); (A / "man").mkdir(exist_ok=True); (A / "crops/npz").mkdir(parents=True, exist_ok=True)
rep = {}


def row(r, dom, vp):
    return dict(id=f"{dom}__{r['take_id']}", take_id=r["take_id"], rel_path=f"{dom}__{r['take_id']}.npz", domain=dom,
                raw_sentence=r["raw_sentence"], transcript=r["transcript"], video_path=str(vp))


train_txt = set()
for src, dom in (("dc_s3_train", "s3"), ("dc_s3ov_train", "s3ov"), ("dc_real_all", "real")):
    rows, miss = [], []
    for r in jl(f"{TR}/{src}.jsonl"):
        vp = CROP / f"{dom}__{r['take_id']}.npz"
        (rows if vp.exists() else miss).append(r)
    out = [row(r, dom, CROP / f"{dom}__{r['take_id']}.npz") for r in rows]
    wl(A / f"split/roles/t_{dom}_{'all' if dom == 'real' else 'train'}.jsonl", out)
    train_txt |= {tn(r["transcript"]) for r in rows}
    rep[src] = dict(rows=len(out), missing_crop=[r["take_id"] for r in miss])

# val65 + devcrop manifest
val, man = [], []
for src, dom in (("dc_s3_val", "s3"), ("dc_s3ov_val", "s3ov")):
    for r in jl(f"{TR}/{src}.jsonl"):
        if dom == "s3":
            pos, hms = r["take_id"][1:].split("_"); g = glob.glob(f"{RAW_S3}/*_{int(pos)}-350_*_20261015_{hms}.mp4")
        else:
            g = [p for p in [f"{RAW_S3OV}/{r['take_id']}.mp4"] if os.path.exists(p)]
        assert len(g) == 1, (src, r["take_id"], g)
        val.append(row(r, dom, A / f"crops/npz/{dom}__{r['take_id']}.npz")); man.append(dict(id=f"{dom}__{r['take_id']}", video=g[0]))
wl(A / "split/roles/t_val65.jsonl", val); wl(A / "crops/devcrop_manifest.jsonl", man); rep["t_val65"] = len(val)

ev_txt = {tn(r["transcript"]) for r in val}
for f in ("a20_home", "a19_s3_oov", "a19_s3ov_test", "a19_s3_test", "a21_v34_test"):
    shutil.copyfile(os.path.realpath(SV / f"a20/split/roles/{f}.jsonl"), A / f"split/roles/{f}.jsonl")
    rs = jl(A / f"split/roles/{f}.jsonl"); ev_txt |= {tn(r.get("transcript") or r.get("raw_sentence")) for r in rs}; rep[f] = len(rs)
for f in ("dc_s3_test", "dc_s3_oov", "dc_s3ov_test", "dc_s3_rainbow"):
    ev_txt |= {tn(r["transcript"]) for r in jl(f"{TR}/{f}.jsonl")}

# extra-row manifests
syn = jl(SV / "a21/man/v4s100.jsonl")
assert not {tn(r["transcript"]) for r in syn} & ev_txt, "synthetic text in eval"
wl(A / "man/v4s100.jsonl", syn); rep["v4s100"] = len(syn)
seen, elig = set(), []
for p in jl(SV / "t2m2/pool/pool.jsonl"):
    t = tn(p["transcript"])
    if p["src"] != "v34" or t in ev_txt or t in train_txt or t in seen: continue
    seen.add(t); vp = CROP / f"{p['id']}.npz"; assert vp.exists(), vp
    elig.append(dict(id=p["id"], take_id=p["take_id"], rel_path=f"{p['id']}.npz", domain="v34real", raw_sentence=p["transcript"],
                     transcript=p["transcript"], norm=p["norm"], video_path=str(vp)))
tr97 = random.Random(20261209).sample(elig, 97)
wl(A / "man/tr97.jsonl", [{**r, "domain": "tr97"} for r in tr97]); wl(A / "man/trall.jsonl", [{**r, "domain": "trall"} for r in elig])
rep.update(v34_pool=sum(p["src"] == "v34" for p in jl(SV / "t2m2/pool/pool.jsonl")), tr97=len(tr97), trall=len(elig))
(A / "prep.json").write_text(json.dumps(rep, indent=1) + "\n"); print(json.dumps(rep, indent=1))
