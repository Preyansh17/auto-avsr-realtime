"""A23 (PLAN 7.23 tests 1/2/4): clip-specific word-count prior in the Qwen n-best chain + scorer for the test outputs.
Candidates = first TOPK=10 distinct normalised n-best entries of a usr2_eval prediction file (a25_chain.py construction:
LM text via home_lm.tidy/norm, app45 context of <=45 words from context_app_original of dc_home_all.jsonl for in-home, EMPTY
context for offline roles, Qwen2.5-0.5B, LAM 0.5, mu 0). score = vsr + 0.5*lm + w*prior, prior = log N(n; a+b*d, sigma^2),
n = candidate word count, d = dur_s (primary) or hold_s (in-home variant; no hold -> dur_s), (a,b,sigma) = live fit in-home,
read fit offline. In-home w by leave-one-day-out over the dates (min chain errors on the other dates, ties -> smaller w).
Offline pooled: re-rank vsr + w*prior (no LM) and vsr + 0.5*lm + w*prior, w = lower median of the LODO picks.
Report = counts only (errors, S/D/I, per date, terciles, paired clip bootstrap 10k seed 0, oracle, stop diagnostics, PASS/FAIL).
usage: a23_chain.py --tag TAG --preds name=path [name=path ...] [--cov ..] [--fits ..] [--dtype bf16]
  name = tag of the system (stock/T0, tta, bn_causal, bn_sameday, bn_perclip, ...); role = basename minus .predictions.json
  (a20_home = in-home; a19_s3_oov a19_s3_test a19_s3ov_test a21_v34_test t_val65 = offline). First in-home file = baseline.
LM cache: $SV/a23/lm/<name>.<role>[.fp32].json {clip: {cand: lm}}.  Output: $SV/a23/score/<tag>.json"""
import argparse, ast, json, math, sys
from functools import lru_cache
from pathlib import Path

SV = "/scratch/pa2753/synvid"
ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True); ap.add_argument("--preds", nargs="+", required=True)
ap.add_argument("--cov", default=f"{SV}/a23/cov/covariates.json"); ap.add_argument("--fits", default=f"{SV}/a23/cov/fits.json")
ap.add_argument("--manifest", default="/scratch/th3482/Dysarthric_ASR/data/patients/splits/semg3_rcv_20261109_v1/roles/dc_home_all.jsonl")
ap.add_argument("--lm", default=f"{SV}/models/Qwen2.5-0.5B"); ap.add_argument("--lm-cache", default=f"{SV}/a23/lm")
ap.add_argument("--out-dir", default=f"{SV}/a23/score"); ap.add_argument("--a25-code", default=f"{SV}/a25/code")
ap.add_argument("--dtype", default="bf16", choices=("fp32", "bf16")); ap.add_argument("--boot", type=int, default=10000)
a = ap.parse_args()
sys.path.insert(0, a.a25_code)
from home_lm import tidy  # noqa: E402
from s3d_lmrescore import norm, edits  # noqa: E402
import numpy as np  # noqa: E402

TOPK, LAM = 10, 0.5
WS = [0, 0.5, 1, 2, 4, 8]
INHOME = "a20_home"; OFFLINE = ["a19_s3_oov", "a19_s3_test", "a19_s3ov_test", "a21_v34_test", "t_val65"]
key = lambda rp: rp.split("/")[-1].removesuffix(".npz")
cov = json.loads(Path(a.cov).read_text()); fits = json.loads(Path(a.fits).read_text())
rows = {key(json.loads(l)["rel_path"]): json.loads(l) for l in Path(a.manifest).read_text().splitlines()}


@lru_cache(None)
def sdi(r, h):
    """(S, D, I) of one alignment (diag > del > ins on ties); S+D+I == edit distance."""
    r, h = r.split(), h.split(); n, m = len(r), len(h)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): D[i][0] = i
    for j in range(m + 1): D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1): D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (r[i - 1] != h[j - 1]))
    s = d = ins = 0; i, j = n, m
    while i or j:
        if i and j and D[i][j] == D[i - 1][j - 1] + (r[i - 1] != h[j - 1]): s += r[i - 1] != h[j - 1]; i -= 1; j -= 1
        elif i and D[i][j] == D[i - 1][j] + 1: d += 1; i -= 1
        else: ins += 1; j -= 1
    assert s + d + ins == D[n][m] == edits(r, h)
    return (s, d, ins)


def app45(row):
    sel, n = [], 0
    for it in reversed(row.get("context_app_original") or []):
        m = len(it["text"].split())
        if n + m > 45: break
        sel.insert(0, it); n += m
    return [it["text"] for it in sel]


_lm = {}


def lm_scores(clip, cands, ctx_sents, cache):
    need = [c for c in cands if c not in cache.get(clip, {})]
    if need:
        if not _lm:  # lazy load: only when some score is missing from the cache
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            dev = "cuda" if torch.cuda.is_available() else "cpu"; tok = AutoTokenizer.from_pretrained(a.lm)
            if dev == "cpu" and a.dtype == "bf16": raise SystemExit("bf16 LM scores must come from the GPU (a25 reference); no GPU here, use --dtype fp32 (cache gets .fp32)")
            m = AutoModelForCausalLM.from_pretrained(a.lm, torch_dtype=torch.bfloat16 if a.dtype == "bf16" else torch.float32).to(dev).eval()
            _lm.update(torch=torch, dev=dev, tok=tok, m=m, dtype_ok=(dev == "cuda" and a.dtype == "bf16"),
                       bos=[tok.bos_token_id] if tok.bos_token_id is not None else [tok.eos_token_id],
                       pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        torch, dev, tok, m, bos, pad = (_lm[k] for k in ("torch", "dev", "tok", "m", "bos", "pad"))
        pre = "".join(tidy(norm(c)) + " " for c in ctx_sents)
        pre_ids = tok(pre, add_special_tokens=False)["input_ids"] if pre else []
        seqs = [bos + pre_ids + tok(tidy(c), add_special_tokens=False)["input_ids"] for c in need]
        L = max(map(len, seqs))
        ids = torch.tensor([s + [pad] * (L - len(s)) for s in seqs], device=dev)
        att = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device=dev)
        with torch.no_grad(): lp = torch.log_softmax(m(input_ids=ids, attention_mask=att).logits.float(), -1)
        st = 1 + len(pre_ids)
        for j, (c, s) in enumerate(zip(need, seqs)):
            cache.setdefault(clip, {})[c] = float(sum(lp[j, k - 1, s[k]] for k in range(st, len(s))))
    return {c: cache[clip][c] for c in cands}


def load(name, path):
    """-> (role, items). item: clip, ref, plain sdi, cands [(text, vsr, lm, n, sdi)], date, d_dur, d_hold."""
    role = Path(path).name.removesuffix(".predictions.json"); P = json.loads(Path(path).read_text())
    cf = Path(a.lm_cache) / f"{name}.{role}{'' if a.dtype == 'bf16' else '.fp32'}.json"
    cache = json.loads(cf.read_text()) if cf.exists() else {}; n0 = sum(len(v) for v in cache.values()); items = []
    for x in P:
        nb, sc = x["nbest"], x["nbest_scores"]
        if isinstance(nb, str): nb, sc = ast.literal_eval(nb), ast.literal_eval(sc)
        clip = key(x["rel_path"]); c = {}
        for t, s in zip(nb, sc):
            k = norm(t)
            if k and k not in c and len(c) < TOPK: c[k] = float(s)
        if not c: c[norm(x["normalized_prediction"])] = 0.0  # empty n-best: keep the plain hypothesis
        ref = x["normalized_ground_truth"]; cv = cov[clip]
        ctx = app45(rows[clip]) if role == INHOME else []
        lm = lm_scores(clip, list(c), ctx, cache)
        hold = cv.get("hold_s") if role == INHOME else None
        items.append(dict(clip=clip, ref=ref, rn=len(ref.split()), plain=sdi(ref, x["normalized_prediction"]),
                          cands=[(t, c[t], lm[t], len(t.split()), sdi(ref, t)) for t in c],
                          date=cv.get("date") or rows.get(clip, {}).get("date"), terc=cv.get("offset_tercile"), oof=cv.get("oof_frac"),
                          d_dur=cv["dur_s"], d_hold=hold if hold is not None else cv["dur_s"]))
    if sum(len(v) for v in cache.values()) != n0:
        cf.parent.mkdir(parents=True, exist_ok=True); cf.write_text(json.dumps(cache))
    return role, items


def prior(n, d, f):
    return -0.5 * ((n - (f["a"] + f["b"] * d)) / f["sigma"]) ** 2 - math.log(f["sigma"] * math.sqrt(2 * math.pi))


def pick(it, w, lam, f, dk):
    """chosen candidate (S,D,I,n_hyp); w == 0 reproduces the a25 chain exactly (first max)."""
    best = max(it["cands"], key=lambda c: c[1] + lam * c[2] + (w * prior(c[3], it[dk], f) if w else 0.0))
    return best[4] + (best[3],)


add = lambda t: (sum(v[0] for v in t), sum(v[1] for v in t), sum(v[2] for v in t))
tot = lambda t: sum(add(t))
rec = lambda t: dict(err=tot(t), S=add(t)[0], D=add(t)[1], I=add(t)[2])


def boot(x, y, B):
    """paired clip bootstrap of sum(y - x) (negative = y better): diff, 95% CI, seed 0."""
    d = np.array(y, float) - np.array(x, float); idx = np.random.RandomState(0).randint(0, len(d), (B, len(d)))
    s = d[idx].sum(1)
    return dict(n=len(d), diff=int(d.sum()), ci=[float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))])


def lodo(items, f, dk):
    """per-w per-clip choices, LODO picks per date, chosen per-clip sdi."""
    ch = {w: [pick(it, w, LAM, f, dk) for it in items] for w in WS}
    dates = sorted({it["date"] for it in items}); picks = {}; sel = [None] * len(items)
    for dt in dates:
        e = {w: sum(sum(c[:3]) for it, c in zip(items, ch[w]) if it["date"] != dt) for w in WS}
        w = min(WS, key=lambda w: (e[w], w)); picks[dt] = w
        for i, it in enumerate(items):
            if it["date"] == dt: sel[i] = ch[w][i][:3]
    return ch, picks, sel


def per_date(items, sd):
    out = {}
    for it, t in zip(items, sd): out[it["date"]] = out.get(it["date"], 0) + sum(t)
    return dict(sorted(out.items()))


def per_terc(items, sd):
    out = {}
    for it, t in zip(items, sd):
        if it["terc"] is not None: out.setdefault(str(it["terc"]), [0, 0]); out[str(it["terc"])][0] += sum(t); out[str(it["terc"])][1] += 1
    return dict(sorted(out.items()))


# ---- load every file, group by tag
files = {}
for p in a.preds:
    name, path = p.split("=", 1); role, items = load(name, path); files.setdefault(name, {})[role] = items
tags = list(files); base = next(t for t in tags if INHOME in files[t]); R = {"tag": a.tag, "baseline": base, "dtype": a.dtype, "files": {}}
flive, fread = fits["live"], fits["read"]
print("tags", tags, "baseline", base, flush=True)
res = {}
for t in tags:
    r = {}; res[t] = r; fr = {}; R["files"][t] = fr
    if INHOME in files[t]:
        its = files[t][INHOME]; n = len(its); fr["n_clips"] = n; fr["words"] = sum(i["rn"] for i in its)
        plain = [i["plain"] for i in its]; chain = [pick(i, 0, LAM, flive, "d_dur")[:3] for i in its]
        r["items"] = its; r["plain"] = plain; r["chain"] = chain
        fr["plain"] = rec(plain); fr["chain"] = rec(chain); fr["plain_per_date"] = per_date(its, plain); fr["chain_per_date"] = per_date(its, chain)
        fr["oracle_errors"] = sum(min(sum(c[4]) for c in i["cands"]) for i in its)
        for vn, dk in (("dur", "d_dur"), ("hold", "d_hold")):
            ch, picks, sel = lodo(its, flive, dk); r[vn] = sel
            fr[f"prior_{vn}"] = dict(lodo=rec(sel), picks=picks, per_date=per_date(its, sel),
                                     fixed_w_descriptive={str(w): rec([c[:3] for c in ch[w]]) for w in WS})
            fr[f"prior_{vn}"]["terciles"] = per_terc(its, sel)
        fr["tercile_plain"] = per_terc(its, plain); fr["tercile_chain"] = per_terc(its, chain)
        # stop diagnostics (chain at w=0 vs reference word count)
        hyp_n = [pick(i, 0, LAM, flive, "d_dur")[3] for i in its]
        mm = sum(1 for i, c, h in zip(its, chain, hyp_n) if c[1] + c[2] > 0 and h != i["rn"]); anyDI = sum(1 for c in chain if c[1] + c[2] > 0)
        res_d = [i["rn"] - (flive["a"] + flive["b"] * i["d_dur"]) for i in its]; res_h = [i["rn"] - (flive["a"] + flive["b"] * i["d_hold"]) for i in its]
        fr["diag"] = dict(clips_DI=anyDI, clips_DI_and_count_mismatch=mm, mismatch_fraction=mm / max(anyDI, 1), mismatch_fraction_of_all_clips=mm / n,
                          clips_count_mismatch=sum(h != i["rn"] for i, h in zip(its, hyp_n)), inhome_refit_sigma=fits.get("inhome_dur", {}).get("sigma"),
                          live_fit_rms_dur=float(np.sqrt(np.mean(np.square(res_d)))), live_fit_rms_hold=float(np.sqrt(np.mean(np.square(res_h)))),
                          resid_sd_dur=float(np.std(res_d, ddof=1)), resid_sd_hold=float(np.std(res_h, ddof=1)), n_hold=sum(1 for i in its if i["d_hold"] != i["d_dur"]))
    offs = [ro for ro in OFFLINE if ro in files[t]]
    if offs: fr["offline_roles"] = offs; r["off"] = [i for ro in offs for i in files[t][ro]]
# offline pooled (w = lower median of this tag's LODO picks, else baseline's)
wbase = sorted(res[base]["dur"] and R["files"][base]["prior_dur"]["picks"].values()); wmed_base = wbase[(len(wbase) - 1) // 2]
for t in tags:
    fr = R["files"][t]; r = res[t]
    if "off" not in r: continue
    pk = sorted(fr["prior_dur"]["picks"].values()) if "prior_dur" in fr else None; w = pk[(len(pk) - 1) // 2] if pk else wmed_base
    its = r["off"]; fr["offline"] = dict(w=w, n_clips=len(its), words=sum(i["rn"] for i in its), plain=rec([i["plain"] for i in its]))
    for vn, lam in (("nolm", 0.0), ("lm", LAM)):
        fr["offline"][vn] = {str(x): rec([pick(i, x, lam, fread, "d_dur")[:3] for i in its]) for x in sorted(set(WS))}
        fr["offline"][vn + "_at_w"] = fr["offline"][vn][str(w)]; fr["offline"][vn + "_w0"] = fr["offline"][vn]["0"]
    fr["offline"]["per_role_plain"] = {ro: tot([i["plain"] for i in files[t][ro]]) for ro in fr["offline_roles"]}
# paired bootstrap
B = a.boot
for t in tags:
    if "plain" not in res[t]: continue
    fr = R["files"][t]; its = res[t]["items"]; fr["boot"] = {"chainprior_vs_chain": boot([sum(c) for c in res[t]["chain"]], [sum(c) for c in res[t]["dur"]], B),
                                                             "chainprior_hold_vs_chain": boot([sum(c) for c in res[t]["chain"]], [sum(c) for c in res[t]["hold"]], B)}
    if t != base:
        bi = {i["clip"]: k for k, i in enumerate(res[base]["items"])}; com = [k for k, i in enumerate(its) if i["clip"] in bi]
        b_ = lambda nm: [sum(res[base][nm][bi[its[k]["clip"]]]) for k in com]; t_ = lambda nm: [sum(res[t][nm][k]) for k in com]
        fr["boot"].update(chain_vs_base_chain=boot(b_("chain"), t_("chain"), B), plain_vs_base_plain=boot(b_("plain"), t_("plain"), B),
                          chainprior_vs_base_chain=boot(b_("chain"), t_("dur"), B))
        # tercile improvement vs baseline chain (errors saved; positive = better)
        imp = {}
        for k in com:
            tc = its[k]["terc"]
            if tc is None: continue
            e = imp.setdefault(str(tc), dict(plain=0, chain=0, n=0)); bk = bi[its[k]["clip"]]
            e["plain"] += sum(res[base]["plain"][bk]) - sum(res[t]["plain"][k]); e["chain"] += sum(res[base]["chain"][bk]) - sum(res[t]["chain"][k]); e["n"] += 1
        fr["tercile_improvement_vs_base"] = dict(sorted(imp.items()))
# per-clip in-home error counts (clip id -> [plain, chain]); counts only, for pooled replication bootstraps (a23_pool.py)
R["per_clip"] = {t: {i["clip"]: [int(sum(p)), int(sum(c))] for i, p, c in zip(res[t]["items"], res[t]["plain"], res[t]["chain"])}
                 for t in tags if "plain" in res[t]}
R["pass"] = {}
out = []; P = lambda s: (print(s, flush=True), out.append(s))
b = R["files"][base]
# validation (hard): plain 117 / 1116 words / 193 clips. The chain number is NOT checked against a25's 93: LM log-probs move by up to
# 0.57 nats across GPUs / library versions (bf16 + padding), which flips near-ties (89 / 92 / 93 seen on the same n-best, PLAN 7.23.2).
# Amendment 7.23.2: every pass threshold is relative to the baseline chain computed in THIS run (bc), fp32 LM scores.
bp, bc = b["plain"]["err"], b["chain"]["err"]
vfail = [m for ok_, m in ((bp == 117, f"baseline plain {bp} != 117"), (b["n_clips"] == 193 and b["words"] == 1116, f"baseline clips/words {b['n_clips']}/{b['words']} != 193/1116")) if not ok_]
P(f"VALIDATION baseline {base}: plain {bp} (117) chain {bc} (a25 bf16: 93; thresholds relative to {bc}, dtype {a.dtype}) {'OK' if not vfail else 'FAILED ' + str(vfail)}")
bDI = b["chain"]["D"] + b["chain"]["I"]
# report
for t in tags:
    fr = R["files"][t]
    if "plain" in fr:
        P(f"[{t}] in-home plain {fr['plain']} chain {fr['chain']} oracle {fr['oracle_errors']}")
        for vn in ("dur", "hold"):
            q = fr[f"prior_{vn}"]; P(f"[{t}] chain+prior({vn}) LODO {q['lodo']} picks {q['picks']} fixed-w errs DESCRIPTIVE (fixed w over all dates, not a result) {[(w, v['err']) for w, v in q['fixed_w_descriptive'].items()]}")
            P(f"[{t}]   per-date {q['per_date']}")
        P(f"[{t}] per-date plain {fr['plain_per_date']} chain {fr['chain_per_date']}")
        P(f"[{t}] tercile [err,n] plain {fr['tercile_plain']} chain {fr['tercile_chain']} prior {fr['prior_dur']['terciles']}")
        P(f"[{t}] diag {fr['diag']}"); P(f"[{t}] boot {json.dumps(fr['boot'])}")
        if "tercile_improvement_vs_base" in fr: P(f"[{t}] tercile improvement vs base {fr['tercile_improvement_vs_base']}")
    if "offline" in fr:
        o = fr["offline"]; P(f"[{t}] offline pooled ({o['n_clips']} clips, roles {fr['offline_roles']}) plain {o['plain']['err']} w={o['w']}: nolm w0 {o['nolm_w0']['err']} -> {o['nolm_at_w']['err']}, lm w0 {o['lm_w0']['err']} -> {o['lm_at_w']['err']}; per-role plain {o['per_role_plain']}")
# pass rules
d = b["diag"]; q = b["prior_dur"]["lodo"]; o = b.get("offline")
t1_off = o is not None and o["n_clips"] == 255 and o["nolm_at_w"]["err"] <= o["nolm_w0"]["err"] and o["lm_at_w"]["err"] <= o["lm_w0"]["err"]
P(f"T1 {'PASS' if q['err'] <= bc - 8 and q['D'] + q['I'] <= bDI - 7 and q['S'] <= b['chain']['S'] and t1_off else 'FAIL'}: chain+prior LODO err {q['err']} (<={bc - 8}), D+I {q['D'] + q['I']} (<={bDI - 7}), S {q['S']} (<= baseline chain S {b['chain']['S']}), offline pooled rerank with prior <= without in both variants (no-LM, LM): {t1_off}")
P(f"STOP-FLAG word-count mismatch among del/ins clips {d['clips_DI_and_count_mismatch']}/{d['clips_DI']} = {d['mismatch_fraction']:.3f} (stop if < 0.25): {'FAIL' if d['mismatch_fraction'] < 0.25 else 'PASS'}; descriptive: of all {b['n_clips']} clips {d['mismatch_fraction_of_all_clips']:.3f}, clips with any hyp/ref count mismatch {d['clips_count_mismatch']}")
P(f"STOP-FLAG residual SD {d['resid_sd_dur']:.2f} words (live fit on in-home dur_s; hold_s {d['resid_sd_hold']:.2f}; in-home refit sigma {d['inhome_refit_sigma']}; RMS dur {d['live_fit_rms_dur']:.2f}) (stop if > 1.2): {'FAIL' if d['resid_sd_dur'] > 1.2 else 'PASS'}")
for t in tags:
    if t == base: continue
    fr = R["files"][t]; full = set(fr.get("offline_roles", [])) == set(OFFLINE) and (b.get("offline") or {}).get("n_clips") == 255
    so = sum(b["offline"]["per_role_plain"][ro] for ro in fr.get("offline_roles", []) if ro in b["offline"]["per_role_plain"]) if b.get("offline") else None  # stock on the SAME roles
    if t.startswith("tta") and "plain" in fr:
        imp = fr.get("tercile_improvement_vs_base", {}); ks = sorted(imp)
        near, far = (imp[ks[0]]["chain"], imp[ks[-1]]["chain"]) if len(ks) >= 2 else (None, None)
        offp = fr.get("offline", {}).get("plain", {}).get("err")
        ok = fr["chain"]["err"] <= bc - 10 and full and offp is not None and so is not None and offp < so and near is not None and far > near
        P(f"T2 [{t}] {'PASS' if ok else 'FAIL'}: chain {fr['chain']['err']} (<={bc - 10}), offline pooled plain {offp} < stock {so} (all 5 offline roles present: {full}), off-centre (tercile {ks[-1] if ks else None}) chain improvement {far} > near-centre (tercile {ks[0] if ks else None}) {near}")
    if t == "e5" and "plain" in fr:  # T7 (7.23.8 as amended in 7.23.8a, before any T7 output): reference = the five members, not stock
        F = R["files"]; MEM = [base, "T0t", "T6oof", "T0tR2", "T6oofR2"]
        def g(k, *p):  # nested get, None when any key is missing
            d = F.get(k)
            for q in p:
                d = d.get(q) if isinstance(d, dict) else None
            return d
        need = {k: g(k, "chain", "err") for k in MEM + ["e2a", "e2b"]}
        if None in need.values() or any(k not in R["per_clip"] for k in MEM + ["e5"]):
            P(f"T7 [{t}] INCOMPLETE: missing tags ({need})")
        else:
            mc = [need[k] for k in MEM]; mp = [g(k, "plain", "err") for k in MEM]; moc = [g(k, "offline", "lm_w0", "err") for k in MEM]
            pcl = R["per_clip"]; clips = sorted(pcl["e5"]); assert all(set(pcl[k]) == set(clips) for k in MEM), "member clip sets differ"
            mvec = [sum(pcl[k][c][1] for k in MEM) / len(MEM) for c in clips]; evec = [pcl["e5"][c][1] for c in clips]
            dd = np.array(evec, float) - np.array(mvec, float); ss = dd[np.random.RandomState(0).randint(0, len(dd), (B, len(dd)))].sum(1)
            lo5, hi5 = float(np.percentile(ss, 2.5)), float(np.percentile(ss, 97.5))
            ec, ep = fr["chain"]["err"], fr["plain"]["err"]; offp = g(t, "offline", "plain", "err"); offc = g(t, "offline", "lm_w0", "err")
            okm = None not in moc and offc is not None
            c1 = ec <= min(mc) and ec <= sum(mc) / 5 - 5; c2 = hi5 < 0; c3 = ep <= sum(mp) / 5
            c4 = full and offp is not None and so is not None and offp <= so and okm and offc <= sum(moc) / 5
            c5 = need["e2a"] <= min(need["T0t"], need["T6oof"]) and need["e2b"] <= min(need["T0tR2"], need["T6oofR2"])
            fr["t7"] = dict(member_chain=dict(zip(MEM, mc)), member_plain=dict(zip(MEM, mp)), member_offline_chain=dict(zip(MEM, moc)),
                            vs_member_mean=dict(diff=float(dd.sum()), ci=[lo5, hi5]), clauses=[c1, c2, c3, bool(c4), c5],
                            oracle=dict(e5=fr["oracle_errors"], members={k: F[k].get("oracle_errors") for k in MEM}))
            P(f"T7 [{t}] {'PASS' if all([c1, c2, c3, c4, c5]) else 'FAIL'}: (1) chain {ec} <= min member {min(mc)} and <= mean {sum(mc) / 5:.1f} - 5 [{c1}]; "
              f"(2) vs per-clip member mean {dd.sum():+.1f} CI [{lo5:.1f}, {hi5:.1f}] upper < 0 [{c2}]; (3) plain {ep} <= member mean {sum(mp) / 5:.1f} [{c3}]; "
              f"(4) offline plain {offp} <= stock {so} and offline chain {offc} <= member mean {sum(moc) / 5 if okm else None} (all 5 roles {full}) [{bool(c4)}]; "
              f"(5) e2a {need['e2a']} <= min(T0t {need['T0t']}, T6oof {need['T6oof']}) and e2b {need['e2b']} <= min(T0tR2 {need['T0tR2']}, T6oofR2 {need['T6oofR2']}) [{c5}]")
            P(f"T7 [{t}] descriptive: vs stock chain {fr['boot']['chain_vs_base_chain']}; oracle e5 {fr['oracle_errors']} members {fr['t7']['oracle']['members']}")
    if t.startswith("bn_") and "plain" in fr:
        offp = fr.get("offline", {}).get("plain", {}).get("err"); c29 = [v for k, v in fr["chain_per_date"].items() if k.endswith("10-29")]; b29 = [v for k, v in b["chain_per_date"].items() if k.endswith("10-29")]
        ok = fr["plain"]["err"] <= 107 and fr["chain"]["err"] <= bc - 8 and bool(c29) and c29[0] < b29[0] and full and offp is not None and so is not None and offp <= so + 1
        P(f"T4 [{t}]{' (primary)' if t == 'bn_causal' else ''} {'PASS' if ok else 'FAIL'}: plain {fr['plain']['err']} (<=107), chain {fr['chain']['err']} (<={bc - 8}), 10-29 chain {c29} < baseline {b29}, offline pooled plain {offp} <= stock {so}+1 (all 5 offline roles present: {full})")
    if t.startswith("fill_") and "plain" in fr:  # T3r (7.23.0): out-of-frame pixel fill; in-home only (no read clip has such pixels)
        bi = {i["clip"]: k for k, i in enumerate(res[base]["items"])}; its = res[t]["items"]
        grp = [k for k, i in enumerate(its) if (i["oof"] or 0) > 0.02]
        gb = sum(sum(res[base]["chain"][bi[its[k]["clip"]]]) for k in grp); gt = sum(sum(res[t]["chain"][k]) for k in grp)
        imp = fr.get("tercile_improvement_vs_base", {}); worst = min((v["chain"] for v in imp.values()), default=None)
        fr["t3r_group"] = dict(n=len(grp), base_chain=gb, chain=gt, plain_base=sum(sum(res[base]["plain"][bi[its[k]["clip"]]]) for k in grp), plain=sum(sum(res[t]["plain"][k]) for k in grp))
        ok = fr["chain"]["err"] <= bc - 8 and gt <= 0.75 * gb and worst is not None and worst >= -3
        P(f"T3r [{t}]{' (primary)' if t == 'fill_rep' else ''} {'PASS' if ok else 'FAIL'}: chain {fr['chain']['err']} (<={bc - 8}), oof>0.02 group ({len(grp)} clips) chain {gt} vs base {gb} (<= {0.75 * gb:.1f}), plain {fr['t3r_group']['plain']} vs {fr['t3r_group']['plain_base']}, worst tercile chain change {-worst if worst is not None else None} (<= +3)")
R["report_lines"] = out
Path(a.out_dir).mkdir(parents=True, exist_ok=True); (Path(a.out_dir) / f"{a.tag}.json").write_text(json.dumps(R, indent=1) + "\n")
R["validation_failed"] = vfail
Path(a.out_dir).mkdir(parents=True, exist_ok=True); (Path(a.out_dir) / f"{a.tag}.json").write_text(json.dumps(R, indent=1) + "\n")
if vfail: raise SystemExit("VALIDATION FAILED: " + "; ".join(vfail) + " (report written with validation_failed; do not use the results)")
print("A23 CHAIN DONE", flush=True)
