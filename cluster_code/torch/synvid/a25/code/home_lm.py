"""semg3 in-home N-best re-ranking with an LLM and the App's own conversation context (11-09).

score (GPU): for one usr2_eval predictions file over the in-home clips, LM log-prob of each distinct candidate (first 20) under
  every context variant, LM text = "<ctx sentence 1>\\n...\\n<ctx sentence k>\\n<Candidate.>" (semg2 lm_score format).
  Context items come from the row field context_app_original (what the App had shown for earlier phrases), newest last:
    c0            no context
    appK_wS       the last K App items said within S seconds before the clip
    labK_wS       the same items, text replaced by the human label of that phrase when it is an in-home clip (upper bound)
  --recontract: candidates are scored in contracted form ("do not" -> "don't", ...), as people write; the normalised
  (expanded) form is kept as the key. Output {rel_path: {variant: {cand: lp}}}.
tune (CPU): new score = vsr + lam * lm + mu * n_words; (lam, mu) chosen by K-fold CV over the fold files given with --folds
  (choose on the other folds by exact-sentence count, ties fewer word errors, then smaller lam / mu; apply to the held-out
  fold), pooled over all clips. Reports exact, <=1 error, word errors, top-5 coverage after re-ranking, per variant, and a
  paired bootstrap (10k) of exact and errors vs no LM and vs an optional reference prediction set (e.g. the App's top-1).
"""
import argparse, json, random, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s3d_lmrescore import norm, pretty, edits  # noqa: E402

CONTR = [("can not", "can't"), ("will not", "won't"), ("do not", "don't"), ("does not", "doesn't"), ("did not", "didn't"),
         ("is not", "isn't"), ("are not", "aren't"), ("was not", "wasn't"), ("were not", "weren't"), ("have not", "haven't"),
         ("has not", "hasn't"), ("had not", "hadn't"), ("would not", "wouldn't"), ("could not", "couldn't"),
         ("should not", "shouldn't"), ("i am", "i'm"), ("let us", "let's"), ("that is", "that's"), ("it is", "it's"),
         ("what is", "what's"), ("there is", "there's"), ("you are", "you're"), ("we are", "we're"), ("they are", "they're"),
         ("i will", "i'll"), ("you will", "you'll"), ("we will", "we'll"), ("i have", "i've"), ("i would", "i'd")]


def recontract(t):
    t = " " + t + " "
    for a, b in CONTR:
        t = t.replace(" " + a + " ", " " + b + " ")
    return t.strip()


def tidy(t):
    """LM display form WITHOUT re-normalising (pretty() would expand contractions again): I-capitalised, sentence case, period."""
    t = " ".join(t.lower().split()); t = re.sub(r"\bi\b", "I", t); t = re.sub(r"\bi'", "I'", t)
    return (t[:1].upper() + t[1:] + ".") if t else t


def variants(row, labels, ks, ws):
    items = row.get("context_app_original") or []
    out = {"c0": []}
    for k in ks:
        for w in ws:
            sel = [it for it in items if it["seconds_before"] <= w][-k:]
            out[f"app{k}_w{w}"] = [it["text"] for it in sel]
            out[f"lab{k}_w{w}"] = [labels.get(it["phrase_id"], it["text"]) for it in sel]
    # v1.8 phone rule: most recent whole sentences, cumulative <= 45 words, no time expiry, joined by a space
    sel, n = [], 0
    for it in reversed(items):
        m = len(it["text"].split())
        if n + m > 45: break
        sel.insert(0, it); n += m
    out["app45"] = [it["text"] for it in sel]; out["lab45"] = [labels.get(it["phrase_id"], it["text"]) for it in sel]
    return out


def score(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.lm); dev = "cuda" if torch.cuda.is_available() else "cpu"
    lm = AutoModelForCausalLM.from_pretrained(a.lm, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
    rows = {json.loads(l)["rel_path"]: json.loads(l) for l in Path(a.manifest).read_text().splitlines()}
    labels = {r["phrase_id"]: r["raw_sentence"] for r in rows.values()}
    ks = [int(x) for x in a.ks.split(",")]; ws = [int(x) for x in a.ws.split(",")]
    P = json.loads(Path(a.pred).read_text()); out = {}
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else [tok.eos_token_id]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for i, x in enumerate(P):
        cands = [c for c in dict.fromkeys(norm(c) for c in x["nbest"]) if c][:20]
        show = [tidy(recontract(c)) if a.recontract else tidy(c) for c in cands]
        res = {}
        for tag, ctx in variants(rows[x["rel_path"]], labels, ks, ws).items():
            if tag != "c0" and not ctx:
                res[tag] = res["c0"]; continue
            sep = " " if tag in ("app45", "lab45") else "\n"
            pre = "".join(tidy(recontract(norm(c)) if a.recontract else norm(c)) + sep for c in ctx)
            pre_ids = tok(pre, add_special_tokens=False)["input_ids"] if pre else []
            seqs = [bos + pre_ids + tok(s, add_special_tokens=False)["input_ids"] for s in show]
            L = max(map(len, seqs))
            ids = torch.tensor([s + [pad] * (L - len(s)) for s in seqs], device=dev)
            att = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device=dev)
            with torch.no_grad():
                lp = torch.log_softmax(lm(input_ids=ids, attention_mask=att).logits.float(), -1)
            st = 1 + len(pre_ids)
            res[tag] = {c: float(sum(lp[j, k - 1, s[k]] for k in range(st, len(s)))) for j, (c, s) in enumerate(zip(cands, seqs))}
        out[x["rel_path"]] = res
        if i % 50 == 0: print(i, flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(out))


TOPK = 20


def pick(x, lmd, lam, mu):
    sc = {}
    for t, s in zip(x["nbest"], x["nbest_scores"]):
        k = norm(t)
        if k and k not in sc and len(sc) < TOPK: sc[k] = s
    tot = {k: sc[k] + lam * lmd.get(k, -1e9 if lam else 0) + mu * len(k.split()) for k in sc}
    return sorted(sc, key=lambda k: -tot[k])


def stats(items, lam, mu):
    ex = le1 = E = N = t5 = 0; per = {}
    for x, lmd in items:
        o = pick(x, lmd, lam, mu); r = x["normalized_ground_truth"].split(); e = edits(r, o[0].split())
        ex += e == 0; le1 += e <= 1; E += e; N += len(r); t5 += " ".join(r) in o[:5]; per[x["rel_path"]] = e
    return dict(exact=ex, le1=le1, err=E, words=N, top5=t5, n=len(items)), per


def boot(a_, b_, keys, B=10000, seed=0):
    rnd = random.Random(seed); d_ex = []; d_er = []
    for _ in range(B):
        s = [rnd.choice(keys) for _ in keys]
        d_ex.append(sum((b_[k] == 0) - (a_[k] == 0) for k in s)); d_er.append(sum(b_[k] - a_[k] for k in s))
    q = lambda v: (sorted(v)[int(.025 * B)], sorted(v)[int(.975 * B) - 1])
    return dict(d_exact=sum((b_[k] == 0) - (a_[k] == 0) for k in keys), ci_exact=q(d_ex),
                d_err=sum(b_[k] - a_[k] for k in keys), ci_err=q(d_er))


def tune(a):
    P = {x["rel_path"]: x for x in json.loads(Path(a.pred).read_text())}
    S = json.loads(Path(a.scores).read_text())
    folds = [[json.loads(l)["rel_path"] for l in Path(f).read_text().splitlines()] for f in a.folds]
    lams = [float(v) for v in a.lams.split(",")]; mus = [float(v) for v in a.mus.split(",")]
    grid = [(l, m) for l in lams for m in mus]
    ref = None
    if a.ref:  # {rel_path: top-1 text} of a reference chain (e.g. the App)
        R = json.loads(Path(a.ref).read_text())
        ref = {k: edits(P[k]["normalized_ground_truth"].split(), norm(v).split()) for k, v in R.items() if k in P}
    tags = sorted(next(iter(S.values())).keys()); rep = {}
    base, base_per = stats([(P[k], {}) for f in folds for k in f], 0, 0); rep["no_lm"] = base
    for tag in tags:
        per = {}; picks = []
        for i, f in enumerate(folds):
            tr = [(P[k], S[k][tag]) for j, g in enumerate(folds) if j != i for k in g]
            best = max(grid, key=lambda g: (lambda s: (s["exact"], -s["err"], -g[0], -g[1]))(stats(tr, *g)[0]))
            picks.append(best); per.update(stats([(P[k], S[k][tag]) for k in f], *best)[1])
        allit = [(P[k], S[k][tag]) for f in folds for k in f]
        tot = dict(exact=sum(v == 0 for v in per.values()), le1=sum(v <= 1 for v in per.values()), err=sum(per.values()), n=len(per))
        keys = sorted(per)
        fx = stats(allit, *a.fixed)[0] if a.fixed else None
        rep[tag] = dict(cv=tot, picks=picks, fixed=fx, vs_no_lm=boot(base_per, per, keys),
                        vs_ref=boot(ref, per, [k for k in keys if k in ref]) if ref else None)
        print(tag, tot, "fixed", fx, picks, rep[tag]["vs_no_lm"]["d_exact"], rep[tag]["vs_no_lm"]["ci_exact"], flush=True)
    if ref: rep["ref"] = dict(exact=sum(v == 0 for v in ref.values()), err=sum(ref.values()), n=len(ref))
    Path(a.out).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score"); s.add_argument("--lm", required=True); s.add_argument("--pred", required=True)
    s.add_argument("--manifest", required=True); s.add_argument("--out", required=True)
    s.add_argument("--ks", default="1,3,8"); s.add_argument("--ws", default="120,600"); s.add_argument("--recontract", action="store_true")
    t = sub.add_parser("tune"); t.add_argument("--pred", required=True); t.add_argument("--scores", required=True)
    t.add_argument("--folds", nargs="+", required=True); t.add_argument("--out", required=True); t.add_argument("--ref", default="")
    t.add_argument("--lams", default="0,0.1,0.2,0.3,0.5,0.75,1,1.5"); t.add_argument("--mus", default="0,0.5,1,2,3")
    t.add_argument("--fixed", type=lambda v: tuple(float(x) for x in v.split(":")), default=None, help="also report lam:mu fixed")
    t.add_argument("--topk", type=int, default=20, help="re-rank only the first K distinct candidates (phone v1.8: 10)")
    a = ap.parse_args()
    if a.cmd == "tune":
        globals()["TOPK"] = a.topk
    {"score": score, "tune": tune}[a.cmd](a)
    assert Path(a.out).exists(), f"no output written: {a.out}"
