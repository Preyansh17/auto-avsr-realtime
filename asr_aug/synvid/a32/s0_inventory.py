"""PLAN 8.1.0 + 8.1b.0 step 0: read-only inventory before any distance (usr2 env: numpy + torch for pack.pt).
Out: a32/s0/inventory.json, summary.md (counts only), ema_code.txt (devcrop smoothing code lines, for 8.1b.4).
usage: s0_inventory.py"""
import collections, glob, json, os, re, subprocess, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SV, A32, R, jl, N, FOLD, b70_texts, b70_runs, ref_rows, series  # noqa: E402

O = A32 / "s0"; O.mkdir(parents=True, exist_ok=True)
INV, L = {}, ["# a32 step 0 inventory (PLAN 8.1.0 / 8.1b.0)", ""]
ex = os.path.exists


def checks(rundir):
    """check.jsonl -> per sid: {seed: (ok, path)}"""
    by = collections.defaultdict(dict)
    for c in jl(f"{rundir}/check.jsonl"): by[c["sid"]][int(c["seed"])] = (bool(c["ok"]), c.get("path"))
    return by


def attempt_stats(rundir, seed0, sids=None):
    by = checks(rundir); sids = sids or sorted(by)
    st = collections.Counter()
    for s in sids:
        a = by.get(s, {})
        if seed0 not in a: st["no_original_row"] += 1; continue
        st["original"] += 1
        ok0, p0 = a[seed0]
        if ok0: st["first_ok"] += 1
        elif any(ok for sd, (ok, _) in a.items() if sd != seed0): st["retry_ok"] += 1
        else: st["none"] += 1
        if not ok0:
            st["orig_failed"] += 1
            if p0 and ex(p0): st["orig_failed_raw_exists"] += 1
    return dict(st)


# ---------------------------------------------------------------- B70 tier A
B = b70_texts(); INV["b70_texts"] = len(B)
runs = b70_runs(); exp_n = {"h": 30, "c": 40}; tierA = []
for r in runs:
    rows = jl(r["rows"]); have = [x for x in rows if ex(x["npz_path"])]
    d = dict(name=r["name"], recipe=r["recipe"], set=r["set"], seed=r["seed"], expected=exp_n[r["set"]], rows=len(rows),
             npz=len(have), valid=sum(1 for x in have if x.get("valid", True)))
    if r["rundir"]: d.update(attempt_stats(r["rundir"], r["seed"]))
    d["lt80"] = d["npz"] < 0.8 * d["expected"]; tierA.append(d)
INV["tierA"] = tierA
mat = collections.defaultdict(dict)
for d in tierA: mat[d["recipe"]][f"{d['set']}{d['seed']}"] = d["npz"]
L += ["## B70 tier A (rows with an npz; expected h 30 / c 40)", "",
      "| recipe | " + " | ".join(f"h s{s}" if s else "h" for s in (0, 1, 3, 5)) + " | " + " | ".join(f"c s{s}" if s else "c" for s in (0, 1, 3, 5)) +
      " | original attempts | first ok | retry ok | none | failed originals with raw |", "|---" * 14 + "|"]
for rec in dict.fromkeys(d["recipe"] for d in tierA):
    ds = [d for d in tierA if d["recipe"] == rec]
    cells = [str(mat[rec].get(f"{s}{sd}", "-")) for s in ("h", "c") for sd in (0, 1, 3, 5)]
    agg = collections.Counter()
    for d in ds:
        for k in ("original", "first_ok", "retry_ok", "none", "orig_failed_raw_exists"): agg[k] += d.get(k, 0)
    L.append(f"| {rec} | " + " | ".join(cells) + f" | {agg['original']} | {agg['first_ok']} | {agg['retry_ok']} | {agg['none']} | {agg['orig_failed_raw_exists']} |")
L += ["", "Runs below 80 % of expected: " + (", ".join(d["name"] for d in tierA if d["lt80"]) or "none"), ""]

# ---------------------------------------------------------------- tier B (heldout30 only)
tierB = []
for d in sorted(glob.glob(str(SV / "a24/v/*")) + glob.glob(str(SV / "a24/k/*"))):
    nm = os.path.basename(d)
    if not re.match(r"^(v5|es06|es10)_s\d+$|^k3", nm): continue
    rows = jl(f"{d}/g5/a/rows.jsonl"); have = [x for x in rows if ex(x["npz_path"])]
    m = re.search(r"_s(\d+)$", nm); seed = int(m.group(1)) if m else 1
    tierB.append(dict(name=nm, dir=d, rows=len(rows), npz=len(have), seed=seed, **attempt_stats(d, seed)))
INV["tierB"] = tierB
L += ["## Tier B (heldout30)", "", "| run | rows | npz | original | first ok | retry ok | none | failed originals with raw |", "|---" * 8 + "|"]
L += [f"| {d['name']} | {d['rows']} | {d['npz']} | {d.get('original', 0)} | {d.get('first_ok', 0)} | {d.get('retry_ok', 0)} | {d.get('none', 0)} | "
      f"{d.get('orig_failed_raw_exists', 0)} |" for d in tierB] + [""]

# ---------------------------------------------------------------- pools
POOLS = {"x1200_v7": "a22/x/gen_v7_c*", "C2": "a27/x/gen_F*_c*", "C2X": "a31/c2x/x/gen_F*_c*"}
pool_by = {}
for g, pat in POOLS.items():
    per = {}
    for d in sorted(glob.glob(str(SV / pat))):
        for sid, a in checks(d).items():
            ok1, p1 = a.get(1, (False, None))
            per[(os.path.basename(d), sid)] = dict(row1=1 in a, ok1=ok1, raw1=bool(p1 and ex(p1)),
                                                   ok_any=any(ok for ok, _ in a.values()), npz=ex(f"{d}/npz/{sid}.npz"))
    pool_by[g] = per
    c = collections.Counter(k for v in per.values() for k, b in v.items() if b)
    INV.setdefault("pools", {})[g] = dict(attempts=len(per), **dict(c))
man = {m: sum(1 for _ in open(SV / f"a25/man/{m}.jsonl")) for m in
       ("x1200_v7", "x1200_v7h1", "x1200_v7h2", "x1200_v7x1", "x1200_v7x2", "x1200_v7h1_hh", "x1200_v7h2_hh") if ex(SV / f"a25/man/{m}.jsonl")}
INV["manifests"] = man
a, b = pool_by["C2"], pool_by["C2X"]; keys = sorted(set(a) & set(b))
pair = collections.Counter()
for k in keys:
    x, y = a[k], b[k]
    pair["matched_attempts"] += 1
    for f in ("row1", "raw1", "ok1", "ok_any", "npz"):
        if x[f] and y[f]: pair[f"both_{f}"] += 1
    if x["raw1"] and y["raw1"] and (x["npz"] or y["npz"]): pair["both_raw1_and_one_npz"] += 1
    if x["ok_any"] or y["ok_any"]: pair["either_ok_any"] += 1
INV["c2_c2x_pairs"] = dict(pair); INV["c2_only"] = len(set(a) - set(b)); INV["c2x_only"] = len(set(b) - set(a))
L += ["## Pools (original attempt = seed 1)", "", "| pool | attempts | seed-1 row | seed-1 raw | seed-1 ok | any ok | npz |", "|---" * 7 + "|"]
for g, s in INV["pools"].items():
    L.append(f"| {g} | {s['attempts']} | {s.get('row1', 0)} | {s.get('raw1', 0)} | {s.get('ok1', 0)} | {s.get('ok_any', 0)} | {s.get('npz', 0)} |")
L += ["", "Manifests: " + ", ".join(f"{k} {v}" for k, v in man.items()), "",
      "C2 vs C2X matched by (chunk dir, sid): " + ", ".join(f"{k} {v}" for k, v in sorted(pair.items())) +
      f"; C2 only {INV['c2_only']}, C2X only {INV['c2x_only']}. Review claim: 2,388.", ""]

# ---------------------------------------------------------------- references
allref = ref_rows(); INV["ref_total"] = len(allref)
lora_ids = {Path(r["video"]).stem for r in jl(SV / "a24/s8/dataset_iphone.jsonl")}
src_n = collections.Counter(r["src"] for r in allref)
keyset = collections.defaultdict(collections.Counter); missing_npz = collections.Counter()
for r in allref:
    if not ex(r["npz"]): missing_npz[r["src"]] += 1; continue
    with np.load(r["npz"], allow_pickle=True) as z: keyset[r["src"]].update(z.files)
refs = {}
for s in src_n:
    rs = [r for r in allref if r["src"] == s]
    refs[s] = dict(rows=len(rs), npz_missing=missing_npz[s], b70_text=sum(1 for r in rs if r["norm"] in B),
                   lora_train=sum(1 for r in rs if r["id"] in lora_ids or r["id"].split("__", 1)[-1] in lora_ids),
                   keys={k: v for k, v in keyset[s].items()},
                   second_take_texts=sum(1 for t, c in collections.Counter(r["norm"] for r in rs).items() if c >= 2))
home = [r for r in allref if r["src"] == "home"]
refs["home"]["by_date"] = dict(collections.Counter(r.get("date") for r in home))
refs["home"]["by_fold"] = dict(collections.Counter(r.get("fold") for r in home))
INV["refs"] = refs; INV["lora_ids"] = len(lora_ids)
L += ["## Real references (before / after B70-text exclusion)", "",
      "| source | rows | npz missing | B70 text | kept | LoRA training clips | texts with >= 2 takes | npz keys (count) |", "|---" * 8 + "|"]
for s, d in refs.items():
    L.append(f"| {s} | {d['rows']} | {d['npz_missing']} | {d['b70_text']} | {d['rows'] - d['b70_text']} | {d['lora_train']} | "
             f"{d['second_take_texts']} | " + ", ".join(f"{k} {v}" for k, v in sorted(d["keys"].items())) + " |")
L += ["", f"Home by date: {refs['home']['by_date']}; by fold: {refs['home']['by_fold']}. LoRA (S8b) ids: {len(lora_ids)}.", ""]

# second takes of B70 sentences (same text, same source / any source)
real_b70 = {}
for r in runs:
    if r["recipe"] != "real": continue
    for x in jl(r["rows"]): real_b70[x["sid"]] = (Path(x["npz_path"]).stem, N(x["transcript"]))
src_of = {r["id"]: r["src"] for r in allref}
src_of.update({Path(r["npz"]).stem: r["src"] for r in allref})
st = collections.Counter()
for sid, (nid, t) in real_b70.items():
    same = [r for r in allref if r["norm"] == t and Path(r["npz"]).stem != nid and r["id"] != nid]
    dev = src_of.get(nid) or ("conv" if nid.startswith("real__") else "mac" if nid.startswith("s3") else "iph" if nid.startswith("v34") else "?")
    st[f"b70_{dev}"] += 1
    if same: st["second_take_any_source"] += 1
    if any(r["src"] == dev for r in same): st["second_take_same_source"] += 1
INV["b70_second_takes"] = dict(st)
L += [f"B70 real clips by source and second takes: {dict(st)} (8.1b.10 uses the second-take margin only if >= 20).", ""]

# MacBook pool clips whose text is not a B70 sentence (8.1.0)
INV["mac_not_b70"] = sum(1 for r in allref if r["src"] == "mac" and r["norm"] not in B)

# v3.4 val clips (expected 43) and devcrop_v34_v1 contents
vs = Path("/scratch/th3482/Dysarthric_ASR/data/patients/semg3/sessions/2026-10-28_openvocab-v3.4")
split_ct = {}
for f in list(vs.rglob("*.jsonl"))[:300]:
    try: c = collections.Counter(json.loads(l).get("split") for l in open(f) if l.strip())
    except Exception: continue
    if any(c.values()) and None not in c: split_ct[str(f.relative_to(vs))] = dict(c)
dv = Path("/scratch/th3482/Dysarthric_ASR/data/patients/derived/devcrop_v34_v1")
INV["v34_manifests_with_split"] = split_ct
INV["devcrop_v34_v1_npz"] = len(list(dv.glob("*.npz"))) if dv.exists() else None
L += ["## iPhone v3.4 val clips", "", f"devcrop_v34_v1 npz files: {INV['devcrop_v34_v1_npz']}"] + \
     [f"- {k}: {v}" for k, v in list(split_ct.items())[:12]] + [""]

# ---------------------------------------------------------------- overlap: ApNet pack, J split, LoRA
import torch  # noqa: E402
pack = torch.load(SV / "t2m2/gen/pack.pt", map_location="cpu", weights_only=False)
ap_tr = {c["id"] for c in pack if not c["val"]}; ap_va = {c["id"] for c in pack if c["val"]}
r0_ids = {nid for sid, (nid, t) in real_b70.items()}
ov = dict(apnet_train=len(ap_tr), apnet_val=len(ap_va), b70_real_in_apnet_train=len(r0_ids & ap_tr), b70_real_in_apnet_val=len(r0_ids & ap_va),
          refs_in_apnet_train={s: sum(1 for r in allref if r["src"] == s and r["norm"] not in B and (r["id"] in ap_tr or Path(r["npz"]).stem in ap_tr)) for s in src_n},
          b70_real_in_lora=len({n.split("__", 1)[-1] for n in r0_ids} & {i.split("__", 1)[-1] for i in lora_ids}))
INV["overlap"] = ov
L += ["## Instrument overlap (8.1b.0, 8.1b.8)", "", f"ApNet pack: train {ov['apnet_train']}, val {ov['apnet_val']}; B70 real clips in train "
      f"{ov['b70_real_in_apnet_train']}, in val {ov['b70_real_in_apnet_val']} (ApNet excluded from scoring). References in ApNet train: "
      f"{ov['refs_in_apnet_train']}. B70 real clips in the S8b LoRA set: {ov['b70_real_in_lora']}. Scoring instruments in 8.1b "
      "(MediaPipe landmarks, stock USR 2.0, AV-HuBERT) were trained on public data only.", ""]

# ---------------------------------------------------------------- stored aperture vs points; models; EMA code
rr = np.random.default_rng(20261213); cmp = {}
grp = {s: [r["npz"] for r in allref if r["src"] == s and ex(r["npz"])] for s in src_n}
grp["c4_s1"] = [x["npz_path"] for x in jl(SV / "a24/c/c4_s1/g5/a/rows.jsonl") if ex(x["npz_path"])]
for g, fs in grp.items():
    cs, sm_p, sm_a = [], [], []
    for f in rr.choice(fs, size=min(40, len(fs)), replace=False):
        with np.load(f, allow_pickle=True) as z:
            zz = {k: z[k] for k in z.files}
        S = series(zz)
        if S is None or "aperture" not in zz: continue
        ap = zz["aperture"].astype(float); a = S["a"]; k = np.isfinite(a) & np.isfinite(ap)
        if k.sum() > 10 and a[k].std() > 0 and ap[k].std() > 0:
            cs.append(np.corrcoef(a[k], ap[k])[0, 1])
            sm_p.append(np.var(np.diff(a[k])) / np.var(a[k])); sm_a.append(np.var(np.diff(ap[k])) / np.var(ap[k]))
    cmp[g] = dict(n=len(cs), corr_med=float(np.median(cs)) if cs else None,
                  roughness_points=float(np.median(sm_p)) if sm_p else None, roughness_stored=float(np.median(sm_a)) if sm_a else None)
INV["points_vs_stored_aperture"] = cmp
L += ["## Inner aperture from points vs stored `aperture` (40 clips per group)", "", "| group | n | median r | roughness points | roughness stored |", "|---" * 5 + "|"]
L += [f"| {g} | {d['n']} | {d['corr_med']} | {d['roughness_points']} | {d['roughness_stored']} |" for g, d in cmp.items()] + [""]

models = {"apnet": ex(SV / "t2m2/g4/apnet.pth"), "usr2_dir": sorted(os.listdir(SV / "models/usr2")) if ex(SV / "models/usr2") else None}
try:
    out = subprocess.run("find /scratch/pa2753 /scratch/th3482 -maxdepth 6 \\( -iname '*avhubert*' -o -iname '*av_hubert*' \\) "
                         "\\( -name '*.pt' -o -name '*.pth' -o -name '*.ckpt' -o -type d \\) 2>/dev/null | grep -v '/derived/' | head -40",
                         shell=True, capture_output=True, text=True, timeout=1500).stdout.split()
except subprocess.TimeoutExpired:
    out = ["TIMEOUT"]
models["avhubert_hits"] = out; INV["models"] = models
L += ["## Models", "", f"ApNet present: {models['apnet']}; models/usr2: {models['usr2_dir']}", f"AV-HuBERT candidates: {out}", ""]

dc = Path("/scratch/th3482/projects/auto-avsr/deliverables/semg3_phone_v1.8_pa_20261105/code/ondevice_reference")
lines = []
for f in sorted(dc.glob("*.py")) + sorted(dc.glob("*.json")) + sorted(dc.glob("*.yaml")):
    t = open(f, errors="replace").read().splitlines()
    for i, l in enumerate(t):
        if re.search(r"ema|alpha", l, re.I):
            lines.append(f"== {f.name}:{i + 1}"); lines += t[max(i - 3, 0): i + 5]
(O / "ema_code.txt").write_text("\n".join(lines) + "\n")
L += [f"EMA code excerpt: {len(lines)} lines in s0/ema_code.txt (read to fix the recursion direction for 8.1b.4).", ""]

json.dump(INV, open(O / "inventory.json", "w"), indent=1, default=str)
(O / "summary.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
