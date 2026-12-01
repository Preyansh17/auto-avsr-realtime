"""PLAN 7.23 T5: does a bigger LM re-rank the in-home n-best better than the deployed Qwen2.5-0.5B?
Same chain as a25_chain.py (first 10 distinct normalised n-best entries, app45 context, tidy() candidate, BOS + context +
candidate, summed candidate-token log-probs, mu 0); only the LM and its weight change. LMs already on the cluster:
Qwen2.5-0.5B (deployed) and gemma-4-E2B-it (no download). Runs in the ltx env (transformers 5.x, needed by Gemma 4).
Scores:  qwen   = vsr + 0.5 * qwen                     (must reproduce the a25 chain: 93 on the T0 soup file)
         gemma  = vsr + lam * gemma, lam leave-one-day-out from GRID          (PRIMARY)
         combo  = vsr + 0.5 * qwen + lam * gemma, lam LODO from {0} + GRID    (descriptive)
Offline roles have no app context (empty context); lam there = median of the 7 LODO picks.
Counts only in stdout / JSON. usage: a23_lmbig.py --preds name=path ... --out OUT.json"""
import argparse, ast, json, os, random, sys
from pathlib import Path

sys.path.insert(0, "/scratch/pa2753/synvid/a25/code")
from home_lm import tidy  # noqa: E402
from s3d_lmrescore import norm  # noqa: E402

SV = "/scratch/pa2753/synvid"; TOPK, LAM_Q = 10, 0.5; GRID = [0.25, 0.5, 0.75, 1.0, 1.5]
HOME = "/scratch/th3482/Dysarthric_ASR/data/patients/splits/semg3_rcv_20261109_v1/roles/dc_home_all.jsonl"
ap = argparse.ArgumentParser(); ap.add_argument("--preds", nargs="+", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--qwen", default=f"{SV}/models/Qwen2.5-0.5B"); ap.add_argument("--gemma", default=f"{SV}/models/gemma-4-E2B-it")
ap.add_argument("--cache", default=f"{SV}/a23/lm"); a = ap.parse_args()
key = lambda rp: rp.split("/")[-1].removesuffix(".npz")
ROWS = {key(json.loads(l)["rel_path"]): json.loads(l) for l in open(HOME) if l.strip()}


def app45(k):
    sel, n = [], 0
    for it in reversed((ROWS.get(k) or {}).get("context_app_original") or []):
        m = len(it["text"].split())
        if n + m > 45: break
        sel.insert(0, it); n += m
    return [it["text"] for it in sel]


def align(r, h):  # S, D, I
    n, m = len(r), len(h); D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): D[i][0] = i
    for j in range(m + 1): D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (r[i - 1] != h[j - 1]))
    i, j, s, d, ins = n, m, 0, 0, 0
    while i or j:
        if i and j and D[i][j] == D[i - 1][j - 1] + (r[i - 1] != h[j - 1]): s += r[i - 1] != h[j - 1]; i -= 1; j -= 1
        elif i and D[i][j] == D[i - 1][j] + 1: d += 1; i -= 1
        else: ins += 1; j -= 1
    return s, d, ins


# ---- candidates
files = {}
for spec in a.preds:
    name, path = spec.split("=", 1); P = json.loads(Path(path).read_text()); clips = []
    for x in P:
        nb, sc = x["nbest"], x["nbest_scores"]
        if isinstance(nb, str): nb, sc = ast.literal_eval(nb), ast.literal_eval(sc)
        c = {}
        for t, s in zip(nb, sc):
            k = norm(t)
            if k and k not in c and len(c) < TOPK: c[k] = float(s)
        clips.append(dict(k=key(x["rel_path"]), ref=x["normalized_ground_truth"].split(), plain=x["normalized_prediction"].split(),
                          c=c, home=key(x["rel_path"]) in ROWS))
    files[name] = clips

# ---- LM scores (cached per LM and file)
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
dev = "cuda" if torch.cuda.is_available() else "cpu"; Path(a.cache).mkdir(parents=True, exist_ok=True)


def load(d):
    tok = AutoTokenizer.from_pretrained(d)
    try:
        m = AutoModelForCausalLM.from_pretrained(d, dtype=torch.bfloat16)
    except Exception as e:  # Gemma 4 checkpoints are ForConditionalGeneration (text path used alone)
        print("AutoModelForCausalLM failed:", type(e).__name__, "-> Gemma4ForConditionalGeneration", flush=True)
        from transformers import Gemma4ForConditionalGeneration
        m = Gemma4ForConditionalGeneration.from_pretrained(d, dtype=torch.bfloat16)
    return tok, m.to(dev).eval()


def score_all(lmname, d):
    out = {}; todo = {}
    for name, clips in files.items():
        f = Path(a.cache) / f"{lmname}_{name}.json"
        out[name] = json.loads(f.read_text()) if f.exists() else {}
        if any(cl["k"] not in out[name] or set(cl["c"]) - set(out[name][cl["k"]]) for cl in clips): todo[name] = f
    if not todo: return out
    tok, lm = load(d)
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else [tok.eos_token_id]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for name, f in todo.items():
        for cl in files[name]:
            have = out[name].setdefault(cl["k"], {}); need = [c for c in cl["c"] if c not in have]
            if not need: continue
            pre = "".join(tidy(norm(t)) + " " for t in app45(cl["k"])) if cl["home"] else ""
            pre_ids = tok(pre, add_special_tokens=False)["input_ids"] if pre else []
            seqs = [bos + pre_ids + tok(tidy(c), add_special_tokens=False)["input_ids"] for c in need]
            L = max(map(len, seqs))
            ids = torch.tensor([s + [pad] * (L - len(s)) for s in seqs], device=dev)
            att = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device=dev)
            with torch.no_grad():
                lp = torch.log_softmax(lm(input_ids=ids, attention_mask=att).logits.float(), -1)
            st = 1 + len(pre_ids)
            for j, (c, s) in enumerate(zip(need, seqs)):
                have[c] = float(sum(lp[j, k - 1, s[k]] for k in range(st, len(s))))
        f.write_text(json.dumps(out[name]) + "\n"); print(lmname, name, "scored", flush=True)
    del lm; torch.cuda.empty_cache()
    return out


Q = score_all("qwen", a.qwen); G = score_all("gemma", a.gemma)


def pick(cl, q, g, lq, lg):
    return max(cl["c"], key=lambda c: cl["c"][c] + lq * q[cl["k"]][c] + lg * g[cl["k"]][c])


def errs(clips, q, g, lq, lg, plain=False):
    per = {}
    for cl in clips:
        h = cl["plain"] if plain else pick(cl, q, g, lq, lg).split(); per[cl["k"]] = align(cl["ref"], h)
    return per


tot = lambda per, ks=None: sum(sum(v) for k, v in per.items() if ks is None or k in ks)
sdi = lambda per: [sum(v[i] for v in per.values()) for i in range(3)]


def lodo(clips, q, g, lq, grid):
    days = sorted({ROWS[cl["k"]]["date"] for cl in clips}); per, picks = {}, {}
    for d in days:
        tr = [cl for cl in clips if ROWS[cl["k"]]["date"] != d]; te = [cl for cl in clips if ROWS[cl["k"]]["date"] == d]
        best = min(grid, key=lambda lg: (tot(errs(tr, q, g, lq, lg)), lg)); picks[d] = best
        per.update(errs(te, q, g, lq, best))
    return per, picks


def boot(pa, pb, n=10000):
    ks = sorted(pa); da = [sum(pa[k]) - sum(pb[k]) for k in ks]; rng = random.Random(0); bs = []
    for _ in range(n): bs.append(sum(da[rng.randrange(len(ks))] for _ in ks))
    bs.sort(); return dict(diff=sum(da), lo=bs[int(0.025 * n)], hi=bs[int(0.975 * n) - 1])


res = {}; LG_OFF = None
for name in sorted(files, key=lambda n: not any(cl["home"] for cl in files[n])):  # home files first (they set LG_OFF)
    clips = files[name]
    q, g = Q[name], G[name]; home = [cl for cl in clips if cl["home"]]; off = [cl for cl in clips if not cl["home"]]; r = {}
    if home:
        base = errs(home, q, g, LAM_Q, 0.0); plain = errs(home, q, g, 0, 0, plain=True)
        gem, gp = lodo(home, q, g, 0.0, GRID); com, cp = lodo(home, q, g, LAM_Q, [0.0] + GRID)
        fixed = {str(lg): tot(errs(home, q, g, 0.0, lg)) for lg in GRID}
        r["home"] = dict(words=sum(len(cl["ref"]) for cl in home), plain=tot(plain), qwen=tot(base), qwen_sdi=sdi(base),
                         gemma_lodo=tot(gem), gemma_sdi=sdi(gem), gemma_picks=gp, combo_lodo=tot(com), combo_sdi=sdi(com),
                         combo_picks=cp, gemma_fixed_descriptive=fixed, boot_gemma_vs_qwen=boot(gem, base),
                         boot_combo_vs_qwen=boot(com, base),
                         oracle=sum(min(sum(align(cl["ref"], c.split())) for c in cl["c"]) for cl in home))
        print(name, "home", {k: v for k, v in r["home"].items() if not isinstance(v, dict)}, flush=True)
        if LG_OFF is None:
            p = sorted(gp.values()); LG_OFF = p[len(p) // 2]
    if off:
        lg = LG_OFF if LG_OFF is not None else 0.5
        r["offline"] = dict(lam=lg, plain=tot(errs(off, q, g, 0, 0, plain=True)), qwen=tot(errs(off, q, g, LAM_Q, 0.0)),
                            gemma=tot(errs(off, q, g, 0.0, lg)), combo=tot(errs(off, q, g, LAM_Q, lg)),
                            words=sum(len(cl["ref"]) for cl in off))
        print(name, "offline", r["offline"], flush=True)
    res[name] = r
pool = {k: sum(r["offline"][k] for r in res.values() if "offline" in r) for k in ("plain", "qwen", "gemma", "combo", "words")}
res["offline_pooled"] = pool; print("offline pooled", pool, flush=True)
h = next((r["home"] for r in res.values() if isinstance(r, dict) and "home" in r), None)
if h:
    print(f"qwen chain reproduction {h['qwen']} (a25 chain: 93 on the T0 soup file)", flush=True)
    ok = h["gemma_lodo"] <= h["qwen"] - 8 and pool["gemma"] <= pool["qwen"]
    print(f"T5 {'PASS' if ok else 'FAIL'}: gemma LODO {h['gemma_lodo']} vs qwen {h['qwen']} (need <= {h['qwen'] - 8}); "
          f"offline gemma {pool['gemma']} vs qwen {pool['qwen']}", flush=True)
Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
