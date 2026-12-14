"""PLAN 7.28 step 0 (CPU): inputs for replicating Tianyu's v1.8 in-home decode (in-beam delayed Qwen word fusion) in our tree.
  1. pydeps: the usr2 env (torch 2.4.1, py3.10) has no transformers. For every module transformers 4.48 needs that the usr2 env
     cannot import, symlink the module and its *.dist-info from the latentsync env (py3.10, numpy 1.26.4) into a28/pydeps.
     torch / numpy are never linked (usr2's own stay first). No download.
  2. fusion context: his home_eval_v1/ctx/app45_ctx.json (193 keys 'inhome/<take_id>') re-keyed to our a25/split a20_home
     rel_path '<take_id>.npz' (usr2_eval looks up FCTX[row['rel_path']]); exact 193 <-> 193 match asserted.
  3. his saved n-bests (read-only) copied with rel_path re-keyed and the role renamed a20_home, for the chain:
     his_plain (fp32, no fusion, decgrid_F1/c0.1_b10 = plain 112), his_q8 (int8+fp16 sim, no fusion), his_q8fus (int8+fp16 sim,
     fusion 0.1 = the 81 chain input), his_fp32fus (fp32, fusion 0.1).
Writes a28/pydeps/, a28/ctx/app45_ctx_a20.json, a28/his/<name>/evaluation/a20_home.predictions.json, a28/prep.json. Counts only.
usage: latentsync python a28_prep.py  (calls the two env pythons)"""
import ast, json, os, subprocess
from pathlib import Path

SV = Path("/scratch/pa2753/synvid"); O = SV / "a28"; HE = Path("/scratch/th3482/Dysarthric_ASR/runs/s3v34/home_eval_v1")
USR2_PY = str(SV / "envs/usr2/bin/python"); LS_PY = str(SV / "envs/latentsync/bin/python")
NEED = ["transformers", "tokenizers", "safetensors", "huggingface_hub", "regex", "filelock", "fsspec", "packaging", "yaml",
        "requests", "tqdm", "typing_extensions", "certifi", "charset_normalizer", "idna", "urllib3"]
NEVER = {"torch", "numpy"}
rep = {}

# 1. pydeps
miss = [m for m in NEED if subprocess.run([USR2_PY, "-I", "-c", f"import {m}"], capture_output=True).returncode != 0]
# latentsync has no tqdm of its own (its transformers finds tqdm in a25/pylib, as the chain jobs run it); probe with that path, no
# user site. Packages without top_level metadata (tokenizers, safetensors) get their dist-info by directory name.
PROBE = """
import importlib.util, importlib.metadata as md, json, sys
from pathlib import Path
pd = md.packages_distributions(); out = {}
for m in sys.argv[1:]:
    s = importlib.util.find_spec(m); assert s is not None, m
    o = s.origin if s.submodule_search_locations is None else list(s.submodule_search_locations)[0]
    par = Path(o).parent; infos = [str(md.distribution(d)._path) for d in pd.get(m, [])]
    if not infos:
        infos = [str(p) for n in {m, m.replace("_", "-")} for p in par.glob(n + "-*.dist-info")]
    assert infos, ("no dist-info", m)
    out[m] = dict(path=o, dist_info=infos, version=Path(infos[0]).name.split("-")[1].removesuffix(".dist"))
print(json.dumps(out))"""
env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONPATH=str(SV / "a25/pylib"))
loc = json.loads(subprocess.run([LS_PY, "-s", "-c", PROBE, *miss], capture_output=True, text=True, check=True, env=env).stdout)
pdir = O / "pydeps"; pdir.mkdir(parents=True, exist_ok=True)
for m in miss:
    assert m not in NEVER
    for src in [loc[m]["path"]] + loc[m]["dist_info"]:
        dst = pdir / Path(src).name
        if os.path.lexists(dst) and not dst.exists(): dst.unlink()  # dangling link from an earlier run
        if not os.path.lexists(dst): os.symlink(src, dst)
rep["pydeps"] = {m: loc[m]["version"] for m in miss}
rep["usr2_already_has"] = [m for m in NEED if m not in miss]

# 2. fusion context re-keyed
rows = [json.loads(l) for l in open(SV / "a25/split/roles/a20_home.jsonl") if l.strip()]
ours = {Path(r["rel_path"]).stem: r["rel_path"] for r in rows}; assert len(ours) == len(rows) == 193
his = json.load(open(HE / "ctx/app45_ctx.json")); hk = {k.split("/")[-1]: v for k, v in his.items()}
assert set(hk) == set(ours), (len(set(hk) ^ set(ours)))
(O / "ctx").mkdir(parents=True, exist_ok=True)
(O / "ctx/app45_ctx_a20.json").write_text(json.dumps({ours[k]: v for k, v in hk.items()}))
# his fusion ctx must be the same text as the chain's re-rank ctx (a23_chain.app45 over the dc_home_all manifest) and must not
# contain the clip's own utterance (label leak). Any mismatch -> exit non-zero (afterok stops the decodes).
import re
MAN = "/scratch/th3482/Dysarthric_ASR/data/patients/splits/semg3_rcv_20261109_v1/roles/dc_home_all.jsonl"
man = {json.loads(l)["rel_path"].split("/")[-1].removesuffix(".npz"): json.loads(l) for l in open(MAN) if l.strip()}
assert set(man) == set(hk), len(set(man) ^ set(hk))
nz = lambda t: re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()
def app45(row):
    sel, n = [], 0
    for it in reversed(row.get("context_app_original") or []):
        m = len(it["text"].split())
        if n + m > 45: break
        sel.insert(0, it); n += m
    return [it["text"] for it in sel]
hv = lambda v: " ".join(v) if isinstance(v, list) else v
import sys; sys.path.insert(0, str(SV / "a25/code")); from s3d_lmrescore import norm  # the chain feeds tidy(norm(sentence)) to the LM
mis = [k for k in hk if nz(hv(hk[k])) != nz(" ".join(norm(t) for t in app45(man[k])))]
refs = {x["rel_path"].split("/")[-1].removesuffix(".npz"): x["normalized_ground_truth"]
        for x in json.load(open(HE / "bp/decgrid_F1/c0.1_b10/evaluation/dc_home_all.predictions.json"))}
# own utterance = same phrase_id or not strictly before the clip; an identical sentence said earlier (seconds_before > 0) is
# genuine app history (3 clips, 19-378 s before; in both his and our contexts) and is counted, not failed
def ctx_items(row):
    t = app45(row); return [it for it in (row.get("context_app_original") or []) if it["text"] in t]
leak = [k for k in hk if any(it.get("phrase_id") == man[k].get("phrase_id") or float(it.get("seconds_before") or 0) <= 0 for it in ctx_items(man[k]))]
rep["ctx_prior_identical_sentence"] = sum(any(nz(it["text"]) == nz(refs[k]) for it in ctx_items(man[k])) for k in hk)
rep["ctx_check"] = dict(mismatch_vs_chain_app45=len(mis), ref_equal_to_ctx_sentence=len(leak), value_type=type(next(iter(hk.values()))).__name__)
print(json.dumps(rep["ctx_check"]))
if mis or leak:
    (O / "prep.json").write_text(json.dumps(rep, indent=1) + "\n"); raise SystemExit(f"ctx check failed: {len(mis)} mismatch, {len(leak)} leak")
rep["ctx"] = dict(clips=len(hk), empty=sum(not hv(v).strip() for v in hk.values()), words_median=sorted(len(hv(v).split()) for v in hk.values())[96])

# 3. his saved n-bests
SRC = {"his_plain": HE / "bp/decgrid_F1/c0.1_b10", "his_q8": HE / "bp/chain/F1_app45_q8/fus_lm0_lb0",
       "his_q8fus": HE / "bp/chain/F1_app45_q8/fus_lm0.1_lb0", "his_fp32fus": HE / "bp/chain/F1_app45_fp32/fus_lm0.1_lb0"}
rep["his"] = {}
for n, d in SRC.items():
    P = json.load(open(d / "evaluation/dc_home_all.predictions.json")); assert len(P) == 193
    for x in P:
        x["rel_path"] = ours[x["rel_path"].split("/")[-1].removesuffix(".npz")]
    od = O / "his" / n / "evaluation"; od.mkdir(parents=True, exist_ok=True)
    (od / "a20_home.predictions.json").write_text(json.dumps(P))
    nb = lambda x: len(ast.literal_eval(x["nbest"])) if isinstance(x.get("nbest"), str) else len(x.get("nbest") or [])
    rep["his"][n] = dict(clips=len(P), keys=sorted(P[0]), plain_err=sum(x.get("edit_distance", 0) for x in P),
                         words=sum(x.get("reference_words", 0) for x in P), nbest_mean=round(sum(nb(x) for x in P) / len(P), 2))
(O / "prep.json").write_text(json.dumps(rep, indent=1) + "\n"); print(json.dumps(rep))
